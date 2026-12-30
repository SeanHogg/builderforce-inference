//! What the shims write, beside what Python does.

use super::*;
use minijinja::context;

fn render(src: &str, ctx: Value) -> String {
    let mut env = Environment::new();
    install(&mut env, Room::new(usize::MAX));
    env.add_template("t", src).unwrap();
    env.get_template("t").unwrap().render(ctx).unwrap()
}

#[test]
fn string_methods() {
    let out = render(
        "{{ s.startswith('<a>') }}|{{ s.split('</think>')[-1].lstrip('\\n') }}|{{ ' x '.strip() }}",
        context! { s => "<a>think</think>\nanswer" },
    );
    // Jinja2 (and minijinja) print Python booleans: `True`.
    assert_eq!(out, "True|answer|x");
}

#[test]
fn dict_items_and_get() {
    let out = render(
        "{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}{{ d.get('zz', 'dflt') }}",
        context! { d => context! { a => 1 } },
    );
    assert_eq!(out, "a=1;dflt");
}

#[test]
fn regression_split_stops_after_the_cuts_it_is_given() {
    // regression: the second argument was ignored, and DeepSeek V3.1's template, which
    // takes what follows the first `</think>`, lost all after a second one.
    let out = render(
        "{{ s.split('|', 1)[1] }} {{ s.split('|') | length }} {{ s.split('|', -1) | length }} {{ s.split('|', 0) | length }}",
        context! { s => "a|b|c" },
    );
    assert_eq!(out, "b|c 3 3 1");
}

#[test]
fn regression_every_form_of_split_honours_its_limit() {
    // regression: without a separator, or with the limit named, there was no limit.
    // Expected: `str.split` of Python 3.
    let cases = [
        ("s.split(None, 1)", r#"["a","b  c "]"#),
        ("s.split(maxsplit=1)", r#"["a","b  c "]"#),
        ("s.split(none, 0)", r#"["a  b  c "]"#),
        ("s.split(None, -1)", r#"["a","b","c"]"#),
        ("s.split()", r#"["a","b","c"]"#),
        ("s.split('  ', maxsplit=1)", r#"["","a  b  c "]"#),
        ("s.split(sep='b', maxsplit=1)", r#"["  a  ","  c "]"#),
        ("'a '.split(None, 1)", r#"["a"]"#),
        ("' '.split(None, 1)", "[]"),
    ];
    for (call, expected) in cases {
        assert_eq!(render(&format!("{{{{ {call} | tojson }}}}"), context! { s => "  a  b  c " }), expected, "{call}");
    }
    let mut env = Environment::new();
    install(&mut env, Room::new(usize::MAX));
    assert!(env.render_str("{{ 'a'.split(nope=1) }}", ()).is_err());
}

#[test]
fn regression_tojson_takes_an_indent_beside_ensure_ascii() {
    // regression: the two together were an error. Expected: `json.dumps` of Python 3.
    let v = context! { v => context! { a => vec![1, 2], b => "<é>", c => Vec::<i32>::new() } };
    let expected = |e: &str| format!("{{\n    \"a\": [\n        1,\n        2\n    ],\n    \"b\": \"<{e}>\",\n    \"c\": []\n}}");
    assert_eq!(render("{{ v | tojson(indent=4, ensure_ascii=False) }}", v.clone()), expected("é"));
    assert_eq!(render("{{ v | tojson(4, ensure_ascii=False) }}", v.clone()), expected("é"));
    assert_eq!(render("{{ v | tojson(ensure_ascii=True, indent=4) }}", v.clone()), expected("\\u00e9"));
    assert_eq!(render("{{ v.a | tojson(ensure_ascii=False, indent=None) }}", v), "[1, 2]");
}

#[test]
fn regression_tojson_with_ensure_ascii_writes_what_python_does() {
    // regression: the argument was an error, so GLM's template with tools failed, and the
    // model got `role: content` lines. Expected: `json.dumps` of Python 3.
    let v = context! { v => context! { a => vec![1, 2], b => "don't <é😀>\n", c => 1.5, d => () } };
    assert_eq!(
        render("{{ v | tojson(ensure_ascii=False) }}", v.clone()),
        r#"{"a": [1, 2], "b": "don't <é😀>\n", "c": 1.5, "d": null}"#
    );
    assert_eq!(
        render("{{ v | tojson(ensure_ascii=True) }}", v.clone()),
        r#"{"a": [1, 2], "b": "don't <\u00e9\ud83d\ude00>\n", "c": 1.5, "d": null}"#
    );
    // Without the argument the filter is minijinja's.
    assert_eq!(render("{{ v.a | tojson }}{{ {'k': '<'} | tojson }}", v), r#"[1,2]{"k":"\u003c"}"#);
}

#[test]
fn tojson_refuses_an_argument_it_does_not_know() {
    let mut env = Environment::new();
    install(&mut env, Room::new(usize::MAX));
    for source in [
        "{{ 1 | tojson(ensure_ascii=False, sort_keys=True) }}",
        "{{ 1 | tojson(nope=1) }}",
    ] {
        assert!(env.render_str(source, ()).is_err(), "{source}");
    }
}

#[test]
fn regression_tojson_refuses_an_indent_wider_than_the_cap() {
    // regression: a template could ask for an indent of any width, and it was allocated.
    let mut env = Environment::new();
    install(&mut env, Room::new(usize::MAX));
    for arguments in ["WIDTH", "indent=WIDTH", "WIDTH, ensure_ascii=False", "indent=WIDTH, ensure_ascii=True"] {
        let with = |width: &str| format!("{{{{ [1] | tojson({}) }}}}", arguments.replace("WIDTH", width));
        assert_eq!(env.render_str(&with("16"), ()).unwrap(), format!("[\n{}1\n]", " ".repeat(16)), "{arguments}");
        for wide in ["17", "9223372036854775807"] {
            let refused = env.render_str(&with(wide), ()).unwrap_err();
            assert!(refused.to_string().contains("at most 16"), "{arguments}: {refused}");
        }
        assert_eq!(env.render_str(&with("False"), ()).unwrap(), "[1]", "{arguments}");
        assert_eq!(env.render_str(&with("True"), ()).unwrap(), "[\n  1\n]", "{arguments}");
    }
    // Nor does a second indent get past it.
    assert!(env.render_str("{{ [1] | tojson(False, indent=17) }}", ()).is_err());
}
