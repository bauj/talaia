//! GDML expressions (design.md, section 3.1).
//!
//! Attribute values are CLHEP expressions: numbers, `+ - * /`, powers (`^` or `**`),
//! parentheses, functions, `pi`, unit names and the names of `<define>` constants,
//! variables, quantities and expressions. Values use CLHEP's system of units, as Geant4's
//! `G4GDMLEvaluator` does: mm, ns, MeV and the positron charge are 1, an angle is in
//! radians. So `2*cm` is 20 and `90*deg` is π/2.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt;

/// Why an expression has no value.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalError(pub String);

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvalError {}

/// What a unit measures, for the unit attributes that must be of one kind
/// (`lunit`, `aunit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dim {
    Length,
    Angle,
    Other,
}

// CLHEP's base units, as Geant4 sets them (G4GDMLEvaluator: setSystemOfUnits with the
// CLHEP values): mm, ns, MeV, eplus, kelvin, mole and candela are 1.
const MM: f64 = 1.0;
const NS: f64 = 1.0;
const MEV: f64 = 1.0;
const E_SI: f64 = 1.602176634e-19;
const JOULE: f64 = 1e-6 * MEV / E_SI;
const SECOND: f64 = 1e9 * NS;
const METER: f64 = 1000.0 * MM;
const KILOGRAM: f64 = JOULE * SECOND * SECOND / (METER * METER);
const COULOMB: f64 = 1.0 / E_SI;
const AMPERE: f64 = COULOMB / SECOND;
const PASCAL: f64 = KILOGRAM / (METER * SECOND * SECOND);

/// Built-in names: the units and mathematical constants Geant4's evaluator knows.
fn builtin(name: &str) -> Option<(f64, Dim)> {
    use Dim::*;
    let l = |v: f64| Some((v, Length));
    let a = |v: f64| Some((v, Angle));
    let o = |v: f64| Some((v, Other));
    let cm = 10.0 * MM;
    match name {
        // Lengths, areas, volumes.
        "m" | "meter" | "metre" => l(METER),
        "km" | "kilometer" | "kilometre" => l(1000.0 * METER),
        "cm" | "centimeter" | "centimetre" => l(cm),
        "mm" | "millimeter" | "millimetre" => l(MM),
        "um" | "micrometer" | "micrometre" | "micron" => l(1e-3 * MM),
        "nm" | "nanometer" | "nanometre" => l(1e-6 * MM),
        "angstrom" => l(1e-7 * MM),
        "fermi" | "fm" => l(1e-12 * MM),
        "pc" | "parsec" => l(3.0856775807e16 * METER),
        "m2" => o(METER * METER),
        "cm2" => o(cm * cm),
        "mm2" => o(MM * MM),
        "km2" => o(1e6 * METER * METER),
        "m3" => o(METER * METER * METER),
        "cm3" => o(cm * cm * cm),
        "mm3" => o(MM * MM * MM),
        "km3" => o(1e9 * METER * METER * METER),
        "L" | "liter" | "litre" => o(1000.0 * cm * cm * cm),
        "dL" => o(100.0 * cm * cm * cm),
        "cL" => o(10.0 * cm * cm * cm),
        "mL" => o(cm * cm * cm),
        // Angles.
        "rad" | "radian" => a(1.0),
        "mrad" | "milliradian" => a(1e-3),
        "deg" | "degree" => a(PI / 180.0),
        "sr" | "steradian" => o(1.0),
        // Time and frequency.
        "s" | "second" => o(SECOND),
        "ms" | "millisecond" => o(1e-3 * SECOND),
        "us" | "microsecond" => o(1e-6 * SECOND),
        "ns" | "nanosecond" => o(NS),
        "ps" | "picosecond" => o(1e-3 * NS),
        "minute" => o(60.0 * SECOND),
        "hour" => o(3600.0 * SECOND),
        "day" => o(86400.0 * SECOND),
        "year" => o(365.0 * 86400.0 * SECOND),
        "Hz" | "hertz" => o(1.0 / SECOND),
        "kHz" | "kilohertz" => o(1e3 / SECOND),
        "MHz" | "megahertz" => o(1e6 / SECOND),
        // Energy, mass, amount, temperature.
        "eV" | "electronvolt" => o(1e-6 * MEV),
        "keV" | "kiloelectronvolt" => o(1e-3 * MEV),
        "MeV" | "megaelectronvolt" => o(MEV),
        "GeV" | "gigaelectronvolt" => o(1e3 * MEV),
        "TeV" | "teraelectronvolt" => o(1e6 * MEV),
        "PeV" | "petaelectronvolt" => o(1e9 * MEV),
        "J" | "joule" => o(JOULE),
        "kg" | "kilogram" => o(KILOGRAM),
        "g" | "gram" => o(1e-3 * KILOGRAM),
        "mg" | "milligram" => o(1e-6 * KILOGRAM),
        "mole" | "mol" => o(1.0),
        "K" | "kelvin" => o(1.0),
        "cd" | "candela" => o(1.0),
        // Electromagnetism, pressure, force, power.
        "eplus" => o(1.0),
        "C" | "coulomb" => o(COULOMB),
        "A" | "ampere" => o(AMPERE),
        "V" | "volt" => o(1e-6 * MEV),
        "W" | "watt" => o(JOULE / SECOND),
        "N" | "newton" => o(JOULE / METER),
        "Pa" | "pascal" => o(PASCAL),
        "bar" => o(1e5 * PASCAL),
        "atmosphere" | "atm" => o(101325.0 * PASCAL),
        "T" | "tesla" => o(1e-6 * MEV * SECOND / (METER * METER)),
        "G" | "gauss" => o(1e-10 * MEV * SECOND / (METER * METER)),
        // Ratios.
        "perCent" | "percent" => o(0.01),
        "perThousand" => o(0.001),
        "perMillion" => o(1e-6),
        // Mathematical constants (CLHEP setStdMath).
        "pi" => o(PI),
        "twopi" => o(2.0 * PI),
        "halfpi" => o(PI / 2.0),
        "e" => o(std::f64::consts::E),
        "gamma" => o(std::f64::consts::EULER_GAMMA),
        _ => None,
    }
}

/// The value of a unit name of the given kind, for `unit`, `lunit` and `aunit`.
pub fn unit(name: &str, dim: Dim) -> Result<f64, EvalError> {
    match builtin(name) {
        Some((v, d)) if d == dim || dim == Dim::Other => Ok(v),
        Some(_) => Err(EvalError(
            format!("'{name}' is not a unit of {dim:?}").to_lowercase(),
        )),
        None => Err(EvalError(format!("unknown unit '{name}'"))),
    }
}

/// The names `<define>` gives values to, on top of the built-in ones.
#[derive(Clone, Debug, Default)]
pub struct Scope {
    names: HashMap<String, f64>,
}

impl Scope {
    pub fn new() -> Scope {
        Scope::default()
    }

    /// Defines `name`. Built-in names (units, `pi`, …) cannot be redefined, as in Geant4.
    /// Returns the previous value when `name` was already defined.
    pub fn define(&mut self, name: &str, value: f64) -> Result<Option<f64>, EvalError> {
        if !is_identifier(name) {
            return Err(EvalError(format!("'{name}' is not a valid name")));
        }
        if builtin(name).is_some() {
            return Err(EvalError(format!(
                "'{name}' is a built-in name (a unit or constant)"
            )));
        }
        Ok(self.names.insert(name.to_string(), value))
    }

    pub fn get(&self, name: &str) -> Option<f64> {
        self.names
            .get(name)
            .copied()
            .or_else(|| builtin(name).map(|b| b.0))
    }

    /// Evaluates a CLHEP expression.
    pub fn eval(&self, expr: &str) -> Result<f64, EvalError> {
        let tokens = lex(expr)?;
        let mut p = Parser {
            tokens: &tokens,
            pos: 0,
            scope: self,
        };
        let v = p.sum()?;
        if p.pos != tokens.len() {
            return Err(EvalError(format!(
                "unexpected {} in '{expr}'",
                tokens[p.pos]
            )));
        }
        if !v.is_finite() {
            return Err(EvalError(format!("'{expr}' is not finite")));
        }
        Ok(v)
    }
}

fn is_identifier(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(f) if f.is_ascii_alphabetic() || f == '_')
        && c.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(char),
}

impl fmt::Display for Tok {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Tok::Num(v) => write!(f, "'{v}'"),
            Tok::Name(n) => write!(f, "'{n}'"),
            Tok::Op(c) => write!(f, "'{c}'"),
        }
    }
}

fn lex(s: &str) -> Result<Vec<Tok>, EvalError> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            // An exponent only when digits follow: in `2*e` or `1e` the e is a name.
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    while j < b.len() && b[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            let text = &s[start..i];
            let v = text
                .parse()
                .map_err(|_| EvalError(format!("bad number '{text}' in '{s}'")))?;
            out.push(Tok::Num(v));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Name(s[start..i].to_string()));
        } else if c == '*' && b.get(i + 1) == Some(&b'*') {
            out.push(Tok::Op('^'));
            i += 2;
        } else if "+-*/^(),".contains(c) {
            out.push(Tok::Op(c));
            i += 1;
        } else {
            return Err(EvalError(format!("unexpected '{c}' in '{s}'")));
        }
    }
    if out.is_empty() {
        return Err(EvalError("empty expression".into()));
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: &'a [Tok],
    pos: usize,
    scope: &'a Scope,
}

impl Parser<'_> {
    fn peek_op(&self) -> Option<char> {
        match self.tokens.get(self.pos) {
            Some(Tok::Op(c)) => Some(*c),
            _ => None,
        }
    }

    fn expect(&mut self, op: char) -> Result<(), EvalError> {
        if self.peek_op() == Some(op) {
            self.pos += 1;
            Ok(())
        } else {
            Err(EvalError(match self.tokens.get(self.pos) {
                Some(t) => format!("expected '{op}', found {t}"),
                None => format!("expected '{op}' at the end"),
            }))
        }
    }

    /// sum := product (('+' | '-') product)*
    fn sum(&mut self) -> Result<f64, EvalError> {
        let mut v = self.product()?;
        while let Some(op @ ('+' | '-')) = self.peek_op() {
            self.pos += 1;
            let r = self.product()?;
            v = if op == '+' { v + r } else { v - r };
        }
        Ok(v)
    }

    /// product := unary (('*' | '/') unary)*
    fn product(&mut self) -> Result<f64, EvalError> {
        let mut v = self.unary()?;
        while let Some(op @ ('*' | '/')) = self.peek_op() {
            self.pos += 1;
            let r = self.unary()?;
            v = if op == '*' { v * r } else { v / r };
        }
        Ok(v)
    }

    /// unary := ('-' | '+') unary | power. A power binds tighter: -2^2 = -4.
    fn unary(&mut self) -> Result<f64, EvalError> {
        match self.peek_op() {
            Some('-') => {
                self.pos += 1;
                Ok(-self.unary()?)
            }
            Some('+') => {
                self.pos += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }

    /// power := primary ('^' unary)?, right-associative.
    fn power(&mut self) -> Result<f64, EvalError> {
        let base = self.primary()?;
        if self.peek_op() == Some('^') {
            self.pos += 1;
            let exp = self.unary()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn primary(&mut self) -> Result<f64, EvalError> {
        let tok = self
            .tokens
            .get(self.pos)
            .cloned()
            .ok_or_else(|| EvalError("expression ends too early".into()))?;
        self.pos += 1;
        match tok {
            Tok::Num(v) => Ok(v),
            Tok::Op('(') => {
                let v = self.sum()?;
                self.expect(')')?;
                Ok(v)
            }
            Tok::Name(name) if self.peek_op() == Some('(') => {
                self.pos += 1;
                let mut args = Vec::new();
                if self.peek_op() != Some(')') {
                    args.push(self.sum()?);
                    while self.peek_op() == Some(',') {
                        self.pos += 1;
                        args.push(self.sum()?);
                    }
                }
                self.expect(')')?;
                call(&name, &args)
            }
            Tok::Name(name) => self
                .scope
                .get(&name)
                .ok_or_else(|| EvalError(format!("unknown name '{name}'"))),
            Tok::Op(c) => Err(EvalError(format!("unexpected '{c}'"))),
        }
    }
}

/// The functions of CLHEP's `setStdMath`.
fn call(name: &str, args: &[f64]) -> Result<f64, EvalError> {
    let one = |f: fn(f64) -> f64| match args {
        [x] => Ok(f(*x)),
        _ => Err(EvalError(format!(
            "{name}() takes 1 argument, not {}",
            args.len()
        ))),
    };
    let two = |f: fn(f64, f64) -> f64| match args {
        [x, y] => Ok(f(*x, *y)),
        _ => Err(EvalError(format!(
            "{name}() takes 2 arguments, not {}",
            args.len()
        ))),
    };
    match name {
        "sin" => one(f64::sin),
        "cos" => one(f64::cos),
        "tan" => one(f64::tan),
        "asin" => one(f64::asin),
        "acos" => one(f64::acos),
        "atan" => one(f64::atan),
        "atan2" => two(f64::atan2),
        "sinh" => one(f64::sinh),
        "cosh" => one(f64::cosh),
        "tanh" => one(f64::tanh),
        "exp" => one(f64::exp),
        "log" => one(f64::ln),
        "log10" => one(f64::log10),
        "sqrt" => one(f64::sqrt),
        "abs" | "fabs" => one(f64::abs),
        "pow" => two(f64::powf),
        "min" => two(f64::min),
        "max" => two(f64::max),
        _ => Err(EvalError(format!("unknown function '{name}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> f64 {
        Scope::new().eval(s).unwrap()
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert_eq!(ev("1+2*3"), 7.0);
        assert_eq!(ev("(1+2)*3"), 9.0);
        assert_eq!(ev("2^3^2"), 512.0);
        assert_eq!(ev("2**3"), 8.0);
        assert_eq!(ev("-2^2"), -4.0);
        assert_eq!(ev("8/2/2"), 2.0);
        assert_eq!(ev("-.5e1 + 1.e-1"), -4.9);
        assert_eq!(ev(" 3 "), 3.0);
    }

    #[test]
    fn units_and_functions() {
        assert_eq!(ev("2*cm"), 20.0);
        assert_eq!(ev("1.5*m"), 1500.0);
        assert!((ev("90*deg") - PI / 2.0).abs() < 1e-15);
        assert!((ev("sin(30*deg)") - 0.5).abs() < 1e-15);
        assert_eq!(ev("pow(2, 10)"), 1024.0);
        assert_eq!(ev("max(1, min(5, 3))"), 3.0);
        // A density: g/cm3 over itself is 1, and 1000 kg/m3 is 1 g/cm3.
        assert!((ev("(1000*kg/m3)/(g/cm3)") - 1.0).abs() < 1e-12);
        // `e` after a number is an exponent only with digits.
        assert!((ev("2*e") - 2.0 * std::f64::consts::E).abs() < 1e-15);
    }

    #[test]
    fn defines_and_errors() {
        let mut s = Scope::new();
        s.define("half", 0.5).unwrap();
        s.define("L_1", 2.0).unwrap();
        assert_eq!(s.eval("L_1*half*mm").unwrap(), 1.0);
        assert_eq!(s.define("half", 0.25).unwrap(), Some(0.5));
        assert!(s.define("mm", 1.0).is_err());
        assert!(s.define("1x", 1.0).is_err());
        for bad in [
            "", "1+", "(1", "foo", "foo(1)", "sin(1,2)", "1 2", "1/0", "2 $ 3",
        ] {
            assert!(s.eval(bad).is_err(), "{bad:?} should fail");
        }
    }

    #[test]
    fn unit_attributes_check_their_kind() {
        assert_eq!(unit("cm", Dim::Length).unwrap(), 10.0);
        assert!((unit("deg", Dim::Angle).unwrap() - PI / 180.0).abs() < 1e-18);
        assert!(unit("deg", Dim::Length).is_err());
        assert!(unit("parsnip", Dim::Length).is_err());
    }
}
