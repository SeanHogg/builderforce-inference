//! Replay: run a recorded skill step by step against the platform (see [`super`]).

use super::POLL;
use crate::model::{ElementRef, RunStatus, Skill, SkillAction, SkillValue, StepOutcome};
use crate::platform::{Observed, Platform};
use crate::procs::Scope;
use crate::RunHooks;
use anyhow::{anyhow, Result};
use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

mod locate;

const WINDOW_WAIT: Duration = Duration::from_secs(20);
const SETTLE: Duration = Duration::from_millis(400);

/// The person took control back (Esc) or pressed Stop.
struct Stop;

struct Runner<'a> {
    /// Secret parameter names: their values are never read back to verify.
    secrets: HashSet<String>,
    platform: Box<dyn Platform>,
    scope: Scope,
    hooks: &'a mut dyn RunHooks,
}

/// Every parameter resolved up front: the value given, else the demonstration's. A
/// secret has no default, so a missing one stops the run before anything moves.
pub fn resolve_params(skill: &Skill, values: &BTreeMap<String, String>) -> Result<BTreeMap<String, String>> {
    let mut resolved = BTreeMap::new();
    for p in &skill.params {
        match values.get(&p.name).cloned().or_else(|| p.default.clone()) {
            Some(v) => {
                resolved.insert(p.name.clone(), v);
            }
            None => return Err(anyhow!("a value for “{}” is needed", p.label)),
        }
    }
    Ok(resolved)
}

pub fn run_skill(skill: &Skill, values: &BTreeMap<String, String>, hooks: &mut dyn RunHooks) -> Result<RunStatus> {
    let resolved = resolve_params(skill, values)?;
    let values = &resolved;
    let child = std::process::Command::new(&skill.program)
        .args(&skill.args)
        .spawn()
        .map_err(|e| anyhow!("could not start {}: {e}", skill.program))?;
    let mut platform = crate::platform::select();
    // Listen for Esc before anything moves, so the person can stop the very first step.
    platform.subscribe()?;
    let mut r = Runner {
        secrets: skill.params.iter().filter(|p| p.secret).map(|p| p.name.clone()).collect(),
        platform,
        scope: Scope::new(child.id(), &skill.program),
        hooks,
    };
    if r.wait_for(WINDOW_WAIT, |r| !r.platform.windows_of(&r.scope.pids()).is_empty()).is_err() {
        return Ok(RunStatus::Stopped);
    }
    for (idx, step) in skill.steps.iter().enumerate() {
        if r.interrupted().is_some() {
            return Ok(RunStatus::Stopped);
        }
        // The person closed the program mid-run: say so, instead of searching for
        // windows that no longer exist until a step times out.
        if !r.scope.root_alive() {
            return Err(anyhow!("{} was closed during the run", skill.program));
        }
        r.hooks.step_started(idx);
        if step.requires_approval {
            if !r.hooks.approve(idx) {
                r.hooks.step_finished(idx, StepOutcome::Denied, None);
                return Ok(RunStatus::Denied);
            }
            r.hooks.step_finished(idx, StepOutcome::Approved, None);
        }
        let (outcome, detail) = match r.perform(&step.action, values) {
            Ok(o) => o,
            Err(StepError::Stop(_)) => return Ok(RunStatus::Stopped),
            Err(StepError::Failed(msg)) => {
                r.hooks.step_finished(idx, StepOutcome::Failed, Some(msg.clone()));
                return Err(anyhow!(msg));
            }
        };
        r.hooks.step_finished(idx, outcome, detail);
        std::thread::sleep(SETTLE);
    }
    Ok(RunStatus::Succeeded)
}

enum StepError {
    Stop(Stop),
    Failed(String),
}

impl From<Stop> for StepError {
    fn from(s: Stop) -> Self {
        StepError::Stop(s)
    }
}

type StepResult = std::result::Result<(StepOutcome, Option<String>), StepError>;

impl Runner<'_> {
    /// Esc from the person (not our own injected input) or Stop from the window.
    fn interrupted(&mut self) -> Option<Stop> {
        while let Some(ev) = self.platform.poll(Duration::ZERO) {
            if matches!(ev, Observed::Key { key, .. } if key.is_escape()) {
                return Some(Stop);
            }
        }
        self.hooks.should_stop().then_some(Stop)
    }

    /// Poll `ready` until it holds or `limit` passes, staying interruptible.
    fn wait_for(&mut self, limit: Duration, mut ready: impl FnMut(&mut Self) -> bool) -> std::result::Result<bool, Stop> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(s) = self.interrupted() {
                return Err(s);
            }
            if ready(self) {
                return Ok(true);
            }
            if Instant::now() >= deadline {
                return Ok(false);
            }
            std::thread::sleep(POLL);
        }
    }

    fn perform(&mut self, action: &SkillAction, values: &BTreeMap<String, String>) -> StepResult {
        match action {
            SkillAction::Click { target } => {
                let (win, el) = self.locate(target)?;
                match (el, win) {
                    (Some(el), _) => {
                        if el.invoke() || el.click() {
                            Ok((StepOutcome::Ok, None))
                        } else {
                            Err(StepError::Failed(format!("could not click “{}”", target.label())))
                        }
                    }
                    (None, Some(w)) => {
                        self.click_at(w.as_ref(), target)?;
                        Ok((StepOutcome::Fallback, Some(format!("“{}” not found; clicked its recorded position", target.label()))))
                    }
                    (None, None) => Err(StepError::Failed(format!("the “{}” window is not open", target.window_title))),
                }
            }
            SkillAction::SetValue { target, value } => {
                let (text, secret) = match value {
                    SkillValue::Literal { text } => (text.clone(), false),
                    SkillValue::Param { name } => (values.get(name).cloned().unwrap_or_default(), self.secrets.contains(name)),
                };
                let (win, el) = self.locate(target)?;
                match (el, win) {
                    (Some(el), _) => {
                        if el.set_value(&text) {
                            // Password fields do not read back; every other value is checked.
                            if secret || el.value().is_some_and(|v| v == text) {
                                return Ok((StepOutcome::Ok, None));
                            }
                        }
                        let _ = el.focus();
                        self.replace_text(&text)?;
                        Ok((StepOutcome::Ok, Some("typed".into())))
                    }
                    (None, Some(w)) => {
                        self.click_at(w.as_ref(), target)?;
                        self.replace_text(&text)?;
                        Ok((StepOutcome::Fallback, Some(format!("“{}” not found; typed at its recorded position", target.label()))))
                    }
                    (None, None) => Err(StepError::Failed(format!("the “{}” window is not open", target.window_title))),
                }
            }
            SkillAction::Keys { keys, target } => {
                if let Some(t) = target {
                    if let (_, Some(el)) = self.locate(t)? {
                        let _ = el.focus();
                    }
                }
                self.platform.send_keys(keys).map_err(|e| StepError::Failed(format!("{e:#}")))?;
                Ok((StepOutcome::Ok, None))
            }
        }
    }

    fn click_at(&mut self, w: &dyn crate::platform::Window, target: &ElementRef) -> std::result::Result<(), StepError> {
        let (wx, wy) = w.origin();
        self.platform.click_at(wx + target.rel_x, wy + target.rel_y).map_err(|e| StepError::Failed(format!("{e:#}")))
    }

    fn replace_text(&mut self, text: &str) -> std::result::Result<(), StepError> {
        self.platform.replace_text(text).map_err(|e| StepError::Failed(format!("{e:#}")))
    }
}
