//! HTTP `Link` header paging (`rel="next"`) and the origin check a followed link is held to.

use anyhow::{anyhow, bail, Result};

/// `scheme://host[:port]` of an absolute URL; `None` for a relative or malformed one.
pub(super) fn origin(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    if scheme.is_empty() || !scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) {
        return None;
    }
    let host_len = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    (host_len > 0).then(|| &url[..scheme.len() + 3 + host_len])
}

/// The `rel="next"` URL of an HTTP `Link` header (`<url>; rel="next", <url>; rel="prev"`),
/// the rel quoted or not and possibly one of several (`rel="next last"`). `Ok(None)` when
/// the header is absent or blank, or has no next link; a header that is not a list of
/// `<url>; params` links is an error, never a silent end of paging.
fn next_link(header: Option<&str>) -> Result<Option<String>> {
    let Some(mut rest) = header.filter(|h| !h.trim().is_empty()) else { return Ok(None) };
    let mut found: Option<String> = None;
    // Every link-value is `<url>` + params, separated by a `,` outside quotes; nothing else
    // may sit between one link's params and the next `<`.
    loop {
        let Some(after) = rest.trim_start().strip_prefix('<') else {
            bail!("malformed Link header {rest:?}");
        };
        let end = after.find('>').ok_or_else(|| anyhow!("malformed Link header: unclosed <{after}"))?;
        let url = &after[..end];
        let tail = &after[end + 1..];
        let mut quoted = false;
        let mut separator = None;
        for (i, c) in tail.char_indices() {
            match c {
                '"' => quoted = !quoted,
                ',' if !quoted => {
                    separator = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let params = &tail[..separator.unwrap_or(tail.len())];
        let is_next = params.split(';').any(|p| {
            p.split_once('=').is_some_and(|(k, v)| {
                k.trim().eq_ignore_ascii_case("rel")
                    && v.trim().trim_matches('"').split_whitespace().any(|r| r.eq_ignore_ascii_case("next"))
            })
        });
        if is_next && found.is_none() {
            found = Some(url.trim().to_string());
        }
        match separator {
            Some(i) => rest = &tail[i + 1..],
            None => return Ok(found),
        }
    }
}

/// The `rel="next"` URL across EVERY `Link` header of a response ([`next_link`]): HTTP lets
/// a server send the list as several headers, which mean the same as one comma-joined
/// header. Blank headers are ignored; a malformed one is an error.
pub(super) fn next_link_of(headers: &[&str]) -> Result<Option<String>> {
    let present: Vec<&str> = headers.iter().copied().filter(|h| !h.trim().is_empty()).collect();
    next_link(Some(&present.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_link_reads_the_next_rel_of_a_link_header() {
        let next = |h: Option<&str>| next_link(h).unwrap();
        assert_eq!(next(None), None, "absent header");
        assert_eq!(next(Some("")), None);
        assert_eq!(next(Some(r#"<https://hf.co/api/x?cursor=a>; rel="next""#)).as_deref(), Some("https://hf.co/api/x?cursor=a"));
        assert_eq!(next(Some("<https://hf.co/p2>; rel=next")).as_deref(), Some("https://hf.co/p2"), "unquoted rel");
        // Several links: the next one wherever it sits, never the prev / last one.
        let many = r#"<https://hf.co/p1>; rel="prev", <https://hf.co/p3?a=1,2>; rel="next", <https://hf.co/p9>; rel="last""#;
        assert_eq!(next(Some(many)).as_deref(), Some("https://hf.co/p3?a=1,2"), "a comma inside the URL is not a separator");
        assert_eq!(next(Some(r#"<https://hf.co/p4>; title="x"; rel="next last""#)).as_deref(), Some("https://hf.co/p4"));
        assert_eq!(next(Some(r#"<https://hf.co/p1>; rel="prev""#)), None, "no next");
    }

    #[test]
    fn regression_a_malformed_link_header_is_an_error_not_the_end_of_paging() {
        for bad in [r#"<https://hf.co/p2; rel="next""#, "https://hf.co/p2; rel=next", "garbage"] {
            assert!(next_link(Some(bad)).is_err(), "{bad:?}");
        }
        assert_eq!(next_link(Some("   ")).unwrap(), None, "a blank header is no header");
    }

    #[test]
    fn regression_text_between_links_of_one_header_is_an_error() {
        assert!(next_link(Some(r#"<https://hf.co/p1>; rel="prev", garbage"#)).is_err());
        assert_eq!(
            next_link(Some(r#"<https://hf.co/p1>; rel="prev", <https://hf.co/p2>; rel="next""#)).unwrap().as_deref(),
            Some("https://hf.co/p2")
        );
    }

    #[test]
    fn regression_the_next_link_is_read_from_every_link_header() {
        // regression: only the first `Link` header was read, so a next link in a second one
        // ended paging after one page.
        let headers = [r#"<https://hf.co/p1>; rel="prev""#, "", r#"<https://hf.co/p3>; rel="next""#];
        assert_eq!(next_link_of(&headers).unwrap().as_deref(), Some("https://hf.co/p3"));
        assert_eq!(next_link_of(&[]).unwrap(), None, "no header");
        assert_eq!(next_link_of(&["  "]).unwrap(), None, "a blank header is no header");
        assert!(next_link_of(&[r#"<https://hf.co/p1>; rel="prev""#, "garbage"]).is_err(), "one malformed header is an error");
    }

    #[test]
    fn origin_is_scheme_and_authority() {
        assert_eq!(origin("https://hf.co/api/x?y=1"), Some("https://hf.co"));
        assert_eq!(origin("http://localhost:8080"), Some("http://localhost:8080"));
        assert_eq!(origin("https://hf.co?x"), Some("https://hf.co"));
        assert_eq!(origin("/api/x"), None, "relative");
        assert_eq!(origin("https:///x"), None, "no host");
    }
}
