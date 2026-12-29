//! Positions kept as f32 pairs keep their low half however a shader compiler
//! orders the sums, which WGSL lets it do.
//!
//! The test reads `less_origin` and `pair_add` from the shader as compiled,
//! writes each float sum as the list of terms a compiler may see (through
//! `let` and brackets, cancelling a term with its opposite, stopping at
//! `rounded`) and adds them in f32 in every order, in one run or as two
//! partial sums. It reads only `let`s and a `return` of sums: rewriting either
//! function another way means updating `Reader`.
//!
//! Not covered: products, fused or factored; more than two partial sums at
//! once; what surrounds the two functions; what a driver does.

use std::collections::HashMap;

/// The names of the two pairs a function takes, and whether it subtracts the second.
const LESS_ORIGIN: ([&str; 4], f64) = (["hi", "lo", "origin_hi", "origin_lo"], -1.0);
const PAIR_ADD: ([&str; 4], f64) = (["a_hi", "a_lo", "b_hi", "b_lo"], 1.0);

#[derive(Clone, Copy, PartialEq)]
enum Term {
    /// A parameter of the function.
    Input(usize),
    /// A sum behind `rounded`, by its index in [`Reader::sums`].
    Guarded(usize),
}

/// Terms added up, each with whether it is subtracted.
type Sum = Vec<(Term, bool)>;

struct Reader<'a> {
    tokens: Vec<&'a str>,
    at: usize,
    inputs: [&'static str; 4],
    /// Whether `rounded` stops a compiler (false: the shader without it).
    guarded: bool,
    lets: HashMap<&'a str, Sum>,
    /// The function's sums, inner ones first.
    sums: Vec<Sum>,
}

impl<'a> Reader<'a> {
    fn next(&mut self) -> &'a str {
        self.at += 1;
        self.tokens[self.at - 1]
    }

    fn expect(&mut self, token: &str) {
        assert_eq!(self.next(), token, "a shape this test cannot read");
    }

    /// Reads a sum and keeps it without the terms that cancel: its index.
    fn keep(&mut self) -> usize {
        let mut left = Sum::new();
        for (term, minus) in self.sum() {
            match left.iter().position(|t| *t == (term, !minus)) {
                Some(opposite) => drop(left.remove(opposite)),
                None => left.push((term, minus)),
            }
        }
        self.sums.push(left);
        self.sums.len() - 1
    }

    fn sum(&mut self) -> Sum {
        let mut sum = self.operand();
        while let sign @ ("+" | "-") = self.tokens[self.at] {
            self.at += 1;
            let operand = self.operand().into_iter();
            sum.extend(operand.map(|(term, minus)| (term, minus != (sign == "-"))));
        }
        sum
    }

    fn operand(&mut self) -> Sum {
        let name = self.next();
        if name == "(" {
            let sum = self.sum();
            self.expect(")");
            return sum;
        }
        if name == "rounded" {
            self.expect("(");
            let sum = if self.guarded {
                vec![(Term::Guarded(self.keep()), false)]
            } else {
                self.sum()
            };
            self.expect(",");
            self.next();
            self.expect(")");
            return sum;
        }
        if let Some(sum) = self.lets.get(name) {
            return sum.clone();
        }
        let name = name.trim_end_matches(".xyz");
        let input = self.inputs.iter().position(|input| *input == name);
        vec![(Term::Input(input.expect("a parameter or a `let`")), false)]
    }
}

/// The sums of function `name` of `source`, and which of them it returns.
fn read(
    source: &str,
    name: &str,
    inputs: [&'static str; 4],
    guarded: bool,
) -> (Vec<Sum>, Vec<usize>) {
    let body = &source[source.find(&format!("fn {name}(")).expect("the function")..];
    let body = &body[body.find("{\n").unwrap() + 2..body.find("\n}").unwrap()];
    let body: String = body
        .lines()
        .map(|l| l.split("//").next().unwrap())
        .collect();
    let body = body.replace("array<vec3<f32>, 2>", "pair");
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    let mut tokens = Vec::new();
    let mut rest = body.trim_start();
    while !rest.is_empty() {
        let end = rest.find(|c: char| !word(c)).unwrap_or(rest.len()).max(1);
        tokens.push(&rest[..end]);
        rest = rest[end..].trim_start();
    }
    let (lets, sums) = (HashMap::new(), Vec::new());
    let mut reader = Reader {
        tokens,
        at: 0,
        inputs,
        guarded,
        lets,
        sums,
    };
    while reader.tokens[reader.at] == "let" {
        reader.at += 1;
        let name = reader.next();
        reader.expect("=");
        let sum = reader.sum();
        reader.lets.insert(name, sum);
        reader.expect(";");
    }
    reader.expect("return");
    let mut returned = Vec::new();
    if reader.tokens[reader.at] == "pair" {
        reader.at += 1;
        reader.expect("(");
        returned.push(reader.keep());
        reader.expect(",");
        returned.push(reader.keep());
        reader.expect(")");
    } else {
        returned.push(reader.keep());
    }
    reader.expect(";");
    (reader.sums, returned)
}

fn orders(count: usize) -> Vec<Vec<usize>> {
    let mut all = vec![Vec::new()];
    for term in 0..count {
        let longer = |order: Vec<usize>| {
            (0..=term).map(move |at| [&order[..at], &[term], &order[at..]].concat())
        };
        all = all.into_iter().flat_map(longer).collect();
    }
    all
}

/// The distance between neighbouring f32 values just past `at`.
fn step(at: f64) -> f64 {
    f64::from(f32::from_bits((at as f32).to_bits() + 1)) - at
}

/// The largest error of function `name` over `cases` (its two positions) and
/// every order of every one of its sums, against f64.
fn error(source: &str, name: &str, guarded: bool, cases: &[[f64; 2]]) -> f64 {
    let (inputs, sign) = if name == "pair_add" {
        PAIR_ADD
    } else {
        LESS_ORIGIN
    };
    let (sums, returned) = read(source, name, inputs, guarded);
    let mut worst = 0f64;
    for case in cases {
        // As SceneDB's rows keep a position: the nearest f32, and what that drops.
        let [p, q] = case.map(|v| [v as f32, (v - f64::from(v as f32)) as f32]);
        let pair = |[hi, lo]: [f32; 2]| f64::from(hi) + f64::from(lo);
        let want = pair(p) + sign * pair(q);
        let inputs = [p[0], p[1], q[0], q[1]];
        for (changed, terms) in sums.iter().enumerate() {
            for order in orders(terms.len()) {
                for split in 0..=terms.len() {
                    let mut values: Vec<f32> = Vec::new();
                    for (k, sum) in sums.iter().enumerate() {
                        let mut parts = [0f32; 2];
                        for i in 0..sum.len() {
                            let (at, part) = if k == changed {
                                (order[i], usize::from(i >= split))
                            } else {
                                (i, 0)
                            };
                            let (term, minus) = sum[at];
                            let value = match term {
                                Term::Input(input) => inputs[input],
                                Term::Guarded(inner) => values[inner],
                            };
                            parts[part] += if minus { -value } else { value };
                        }
                        values.push(parts[0] + parts[1]);
                    }
                    let got: f64 = returned.iter().map(|&sum| f64::from(values[sum])).sum();
                    worst = worst.max((got - want).abs());
                }
            }
        }
    }
    worst
}

/// The errors of `less_origin` and `pair_add` for positions `radius` metres out,
/// a low half near half an f32 step in each.
fn errors(source: &str, guarded: bool, radius: f64) -> [f64; 2] {
    let s = step(radius);
    let (point, parent) = (radius + 0.49 * s, radius + 0.4 * s);
    // The renderer's origins have no low half this near; `origin_pair` allows one.
    let origins = [radius - 100.0, radius - 100.0 + 0.3 * s, radius + 200.0];
    let mirrored = |cases: Vec<[f64; 2]>| {
        let other = cases.iter().map(|case| case.map(|v| -v));
        other.chain(cases.iter().copied()).collect::<Vec<_>>()
    };
    let offsets = [0.09 * s, -37.25, 0.3, 700.5];
    [
        error(
            source,
            "less_origin",
            guarded,
            &mirrored(origins.map(|o| [point, o]).to_vec()),
        ),
        error(
            source,
            "pair_add",
            true,
            &mirrored(offsets.map(|o| [o, parent]).to_vec()),
        ),
    ]
}

/// The hierarchy resolve as compiled, with the joins' shared functions.
fn source() -> String {
    helio_scene_derivations::validation_sources()[0]
        .1
        .replace("\r\n", "\n")
}

#[test]
fn pairs_keep_their_low_half_in_every_order_of_the_sums() {
    // A small moon, the Moon, Earth.
    for radius in [16_000.0, 1_737_000.0, 6_371_000.0] {
        let errors = errors(&source(), true, radius);
        println!("{radius} m out: less_origin, pair_add off by {errors:?} m at most");
        assert!(
            errors.iter().all(|e| *e < 1e-3),
            "{radius} m out: {errors:?}"
        );
    }
}

/// The test above can fail: without `less_origin`'s guard, and without the last
/// one of `pair_add`, an order loses about half an f32 step at Earth's radius.
#[test]
fn without_a_guard_an_order_loses_a_quarter_metre_on_earth() {
    let last = "lo - rounded(hi - s, u.one)";
    assert_eq!(
        source().matches(last).count(),
        1,
        "the last step of pair_add"
    );
    let open = source().replace(last, "lo - (hi - s)");
    let errors = errors(&open, false, 6_371_000.0);
    println!("unguarded: less_origin, pair_add off by {errors:?} m at most");
    assert!(errors.iter().all(|e| (0.2..0.26).contains(e)), "{errors:?}");
}
