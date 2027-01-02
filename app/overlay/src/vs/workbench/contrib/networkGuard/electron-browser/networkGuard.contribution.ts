/**
 * What a person sees of network protection: its settings, the status bar item, the list of blocked hosts and the
 * question whether to approve one. The main process and each Node process enforce the policy
 * (`platform/networkGuard`); nothing here can let a connection through except by changing the settings.
 */
import { RunOnceScheduler } from '../../../../base/common/async.js';
import { onUnexpectedError } from '../../../../base/common/errors.js';
import { Disposable } from '../../../../base/common/lifecycle.js';
import { language } from '../../../../base/common/platform.js';
import { format } from '../../../../base/common/strings.js';
import { URI } from '../../../../base/common/uri.js';
import { ILocalizedString } from '../../../../platform/action/common/action.js';
import { Action2, registerAction2 } from '../../../../platform/actions/common/actions.js';
import { BrowserViewCommandId } from '../../../../platform/browserView/common/browserView.js';
import { ICommandService } from '../../../../platform/commands/common/commands.js';
import { ConfigurationTarget, IConfigurationService } from '../../../../platform/configuration/common/configuration.js';
import { ConfigurationScope, Extensions as ConfigurationExtensions, IConfigurationRegistry } from '../../../../platform/configuration/common/configurationRegistry.js';
import { IFileService } from '../../../../platform/files/common/files.js';
import { ServicesAccessor } from '../../../../platform/instantiation/common/instantiation.js';
import { BLOCKED_FILE, BlockedConnection, parseBlockedLog, summarizeBlocked } from '../../../../platform/networkGuard/common/blockedLog.js';
import { FIRST_PARTY_HOSTS, isHostAllowed, NETWORK_ACCESS_VALUES, NetworkAccess, NetworkGuardSetting, NetworkPolicy, normalizeHostPattern, resolveNetworkPolicy } from '../../../../platform/networkGuard/common/networkPolicy.js';
import { INotificationService, Severity } from '../../../../platform/notification/common/notification.js';
import { IQuickInputService, IQuickPickItem, QuickPickInput } from '../../../../platform/quickinput/common/quickInput.js';
import { Registry } from '../../../../platform/registry/common/platform.js';
import { IWorkbenchContribution, registerWorkbenchContribution2, WorkbenchPhase } from '../../../common/contributions.js';
import { INativeWorkbenchEnvironmentService } from '../../../services/environment/electron-browser/environmentService.js';
import { IHostService } from '../../../services/host/browser/host.js';
import { IPreferencesService } from '../../../services/preferences/common/preferences.js';
import { IStatusbarEntry, IStatusbarService, StatusbarAlignment } from '../../../services/statusbar/browser/statusbar.js';
import { BROWSER_SEARCH_NONE, BrowserSearchEngineSettingId } from '../../browserView/common/browserSearch.js';
import { networkGuardCatalog, NetworkGuardMessages, networkGuardMessages } from '../common/networkGuardMessages.js';

const MANAGE_COMMAND = 'builderforceDesktop.network.manage';
const BLOCKED_COMMAND = 'builderforceDesktop.network.reviewBlocked';

const text = networkGuardMessages(language);
const both = (key: keyof NetworkGuardMessages): ILocalizedString => ({ value: text[key], original: networkGuardCatalog.en[key] });

const registry = Registry.as<IConfigurationRegistry>(ConfigurationExtensions.Configuration);
registry.registerConfiguration({
	id: 'networkGuard',
	title: text.title,
	type: 'object',
	properties: {
		[NetworkGuardSetting.Access]: {
			type: 'string',
			enum: [...NETWORK_ACCESS_VALUES],
			enumItemLabels: NETWORK_ACCESS_VALUES.map(value => text[value]),
			enumDescriptions: NETWORK_ACCESS_VALUES.map(value => text[`${value}Detail`]),
			default: 'approved',
			markdownDescription: text.settingAccess,
			// A folder's settings must never open the network, so neither setting can be set by a workspace.
			scope: ConfigurationScope.APPLICATION,
		},
		[NetworkGuardSetting.ApprovedHosts]: {
			type: 'array',
			items: { type: 'string' },
			uniqueItems: true,
			default: [...FIRST_PARTY_HOSTS],
			markdownDescription: text.settingHosts,
			scope: ConfigurationScope.APPLICATION,
		},
	},
});
registry.registerDefaultConfigurations([{
	overrides: {
		// Upstream sends what is typed in the address bar to Bing unless it is an address.
		[BrowserSearchEngineSettingId]: BROWSER_SEARCH_NONE,
		// A local app opens in the protected browser, not in the system browser.
		'workbench.browser.openLocalhostLinks': true,
	}
}]);

function policyOf(configurationService: IConfigurationService): NetworkPolicy {
	return resolveNetworkPolicy({
		access: configurationService.getValue(NetworkGuardSetting.Access),
		approvedHosts: configurationService.getValue(NetworkGuardSetting.ApprovedHosts),
		// The same user-level read the extension makes: a folder cannot change the mode.
		inferenceMode: configurationService.inspect(NetworkGuardSetting.InferenceMode).userValue,
	});
}

const canApprove = (policy: NetworkPolicy): boolean => policy.access === 'approved' && !policy.suspended;

async function approveHosts(configurationService: IConfigurationService, hosts: readonly string[]): Promise<void> {
	const current = configurationService.getValue<string[]>(NetworkGuardSetting.ApprovedHosts);
	const added = hosts.map(normalizeHostPattern).filter(host => host !== undefined);
	await configurationService.updateValue(NetworkGuardSetting.ApprovedHosts, [...new Set([...current, ...added])], ConfigurationTarget.USER);
}

const blockedLog = (environmentService: INativeWorkbenchEnvironmentService): URI => URI.joinPath(URI.file(environmentService.userDataPath), BLOCKED_FILE);

async function readBlocked(fileService: IFileService, resource: URI): Promise<BlockedConnection[]> {
	return parseBlockedLog((await fileService.readFile(resource, { atomic: false })).value.toString());
}

class NetworkGuardContribution extends Disposable implements IWorkbenchContribution {
	static readonly ID = 'workbench.contrib.networkGuard';

	private readonly log: URI;
	private readonly asked = new Set<string>();
	private readonly startedAt = Date.now();
	private blocked: readonly BlockedConnection[] = [];

	constructor(
		@IConfigurationService private readonly configurationService: IConfigurationService,
		@IStatusbarService statusbarService: IStatusbarService,
		@IFileService private readonly fileService: IFileService,
		@INativeWorkbenchEnvironmentService environmentService: INativeWorkbenchEnvironmentService,
		@INotificationService private readonly notificationService: INotificationService,
		@IHostService private readonly hostService: IHostService,
	) {
		super();
		this.log = blockedLog(environmentService);
		const status = this._register(statusbarService.addEntry(this.status(), NetworkGuardContribution.ID, StatusbarAlignment.RIGHT, 100));
		const refresh = this._register(new RunOnceScheduler(() => {
			this.readLog().then(() => status.update(this.status()), onUnexpectedError);
		}, 250));
		this._register(fileService.watch(this.log));
		this._register(fileService.onDidFilesChange(event => {
			if (event.contains(this.log)) {
				refresh.schedule();
			}
		}));
		this._register(configurationService.onDidChangeConfiguration(event => {
			if (Object.values(NetworkGuardSetting).some(key => event.affectsConfiguration(key))) {
				status.update(this.status());
			}
		}));
		refresh.schedule();
	}

	private status(): IStatusbarEntry {
		const policy = policyOf(this.configurationService);
		const label = policy.suspended ? text.suspended : text[policy.access];
		const detail = policy.suspended ? text.suspendedDetail : text[`${policy.access}Detail`];
		const count = summarizeBlocked(this.blocked).length;
		const record = count ? format(text.blockedCount, count) : text.noneBlocked;
		return {
			name: text.title,
			text: `$(shield) ${label}`,
			ariaLabel: `${text.title}: ${label}`,
			tooltip: `${text.title}: ${detail}\n${record}`,
			kind: policy.access === 'open' ? 'warning' : undefined,
			command: MANAGE_COMMAND,
		};
	}

	private async readLog(): Promise<void> {
		this.blocked = await readBlocked(this.fileService, this.log);
		const policy = policyOf(this.configurationService);
		// What a page loads from other hosts is only listed: one page can ask for dozens. Each host is asked about once.
		if (!canApprove(policy) || !this.hostService.hasFocus) {
			return;
		}
		for (const { host, source, at } of this.blocked) {
			if (host && source !== 'subresource' && at >= this.startedAt && !this.asked.has(host) && !isHostAllowed(policy, host)) {
				this.asked.add(host);
				this.ask(host, source === 'page' ? text.pageBlocked : text.appBlocked);
			}
		}
	}

	private ask(host: string, message: string): void {
		this.notificationService.prompt(Severity.Info, format(message, host), [
			{
				label: format(text.approve, host),
				run: () => approveHosts(this.configurationService, [host]).then(() => this.notificationService.info(format(text.approvedReload, host)), onUnexpectedError),
			},
			{ label: text.keepBlocked, run: () => { } },
		]);
	}
}

registerWorkbenchContribution2(NetworkGuardContribution.ID, NetworkGuardContribution, WorkbenchPhase.AfterRestored);

interface ManagePick extends IQuickPickItem {
	run(): Promise<unknown>;
}

registerAction2(class extends Action2 {
	constructor() {
		super({ id: MANAGE_COMMAND, title: both('commandManage'), category: both('category'), f1: true });
	}

	override async run(accessor: ServicesAccessor): Promise<void> {
		const configurationService = accessor.get(IConfigurationService);
		const commandService = accessor.get(ICommandService);
		const preferencesService = accessor.get(IPreferencesService);
		const quickInputService = accessor.get(IQuickInputService);

		const policy = policyOf(configurationService);
		const chosen = configurationService.getValue<NetworkAccess>(NetworkGuardSetting.Access);
		const picks: QuickPickInput<ManagePick>[] = [
			...NETWORK_ACCESS_VALUES.map((value): ManagePick => ({
				label: text[value],
				description: value === chosen ? text.current : undefined,
				detail: text[`${value}Detail`],
				run: () => configurationService.updateValue(NetworkGuardSetting.Access, value, ConfigurationTarget.USER),
			})),
			{ type: 'separator' },
			{ label: `$(globe) ${text.openBrowser}`, run: () => commandService.executeCommand(BrowserViewCommandId.Open) },
			{ label: `$(list-unordered) ${text.review}`, run: () => commandService.executeCommand(BLOCKED_COMMAND) },
			{ label: `$(edit) ${text.editHosts}`, run: () => preferencesService.openUserSettings({ query: NetworkGuardSetting.ApprovedHosts }) },
		];
		const pick = await quickInputService.pick(picks, {
			title: text.title,
			placeHolder: policy.suspended ? text.suspendedDetail : text[`${policy.access}Detail`],
		});
		await pick?.run();
	}
});

registerAction2(class extends Action2 {
	constructor() {
		super({ id: BLOCKED_COMMAND, title: both('commandBlocked'), category: both('category'), f1: true });
	}

	override async run(accessor: ServicesAccessor): Promise<void> {
		const configurationService = accessor.get(IConfigurationService);
		const notificationService = accessor.get(INotificationService);
		const quickInputService = accessor.get(IQuickInputService);
		const fileService = accessor.get(IFileService);
		const resource = blockedLog(accessor.get(INativeWorkbenchEnvironmentService));

		const policy = policyOf(configurationService);
		const hosts = summarizeBlocked(await readBlocked(fileService, resource)).filter(({ host }) => host && !isHostAllowed(policy, host));
		if (!hosts.length) {
			notificationService.info(text.noneBlocked);
			return;
		}
		const items = hosts.map(({ host, count }): IQuickPickItem => ({ label: host, description: format(text.attempts, count) }));
		if (!canApprove(policy)) {
			await quickInputService.pick(items, { title: text.review, placeHolder: text.cannotApprove });
			return;
		}
		const chosen = await quickInputService.pick(items, { title: text.review, placeHolder: text.pickToApprove, canPickMany: true });
		if (chosen?.length) {
			await approveHosts(configurationService, chosen.map(item => item.label));
		}
	}
});
