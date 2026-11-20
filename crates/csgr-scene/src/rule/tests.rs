use super::*;

fn parse(s: &str) -> Rule {
    s.parse().unwrap_or_else(|e| panic!("{s}: {e}"))
}

#[test]
fn rules_read_and_print_back() {
    for (text, want) in [
        ("pv ECAL*", Rule::Placements(vec!["ECAL*".into()])),
        (
            "lv \"Absorber*\" B",
            Rule::Volumes(vec!["Absorber*".into(), "B".into()]),
        ),
        ("solid *Trd", Rule::Solids(vec!["*Trd".into()])),
        ("mat G4_AIR", Rule::Materials(vec!["G4_AIR".into()])),
        (
            "path /World/cave/ITS*",
            Rule::Path(vec!["World".into(), "cave".into(), "ITS*".into()]),
        ),
        (
            "in lv A",
            Rule::Inside(Box::new(Rule::Volumes(vec!["A".into()]))),
        ),
        ("all", Rule::All),
    ] {
        let r = parse(text);
        assert_eq!(r, want, "{text}");
        assert_eq!(parse(&r.to_string()), r, "{text} → {r}");
    }
    // Precedence: not, then and, then or; printing keeps the meaning.
    let r = parse("lv A or lv B and not (lv C, mat M)");
    let want = Rule::Volumes(vec!["A".into()]).or(Rule::Volumes(vec!["B".into()]).and(
        Rule::Volumes(vec!["C".into()])
            .or(Rule::Materials(vec!["M".into()]))
            .not(),
    ));
    assert_eq!(r, want);
    for text in [
        "lv A or lv B and not (lv C, mat M)",
        "(lv A | lv B) & lv C",
        "lv A & (lv B & lv C)",
        "in (lv A | pv B) & !all",
        "pv \"with space\" \"quote\\\"d\" \"and\"",
    ] {
        let r = parse(text);
        assert_eq!(parse(&r.to_string()), r, "{text} → {r}");
    }
    // A keyword as a name needs quotes.
    assert_eq!(parse("lv \"in\""), Rule::Volumes(vec!["in".into()]));
}

#[test]
fn bad_rules_say_why() {
    for (text, why) in [
        ("", "ends too soon"),
        ("ECAL", "unknown word `ECAL`"),
        ("lv", "`lv` needs names"),
        ("lv A &", "ends too soon"),
        ("(lv A", "missing `)`"),
        ("lv A)", "unexpected `)`"),
        ("path World/A", "starts with `/`"),
        ("path /World//A", "empty level"),
        ("lv \"A", "missing `\"`"),
    ] {
        let e = text.parse::<Rule>().unwrap_err();
        assert!(e.contains(why), "{text}: {e}");
    }
}

#[test]
fn patterns() {
    assert!(glob("ECAL*", "ECAL_1"));
    assert!(glob("*", ""));
    assert!(glob("E?AL", "ECAL"));
    assert!(glob("*Trd*x", "aTrdbbx"));
    assert!(!glob("ECAL", "ECAL_1"));
    assert!(!glob("E?AL", "EAL"));
    assert!(glob("a*b*c", "abxbxc"));
    assert!(!glob("a*b*c", "abxbx"));
    assert!(matches("vol", "vol0x1f2e"));
    assert!(!matches("vol", "vol0xzz"));
}
