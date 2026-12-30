"""Draws the static diagrams. Run from the project root: python3 tools/make_diagrams.py"""
import math, html
INK, MUTED, LINE, MIST, B, R, A, G = "#16243b", "#54657a", "#b9c6d4", "#f1f5f9", "#2456a6", "#c2385a", "#d98e04", "#1b6e4f"
class D:
    def __init__(s, name, w, h, alt): s.n, s.w, s.h, s.alt, s.o = name, w, h, alt, []
    def t(s, x, y, txt, size=17, c=INK, w=500, a="middle", mono=False, it=False):
        f = 'font-family="JetBrains Mono, monospace"' if mono else ('font-family="Literata, Georgia, serif" font-style="italic"' if it else "")
        s.o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{a}" {f}>{txt if "<tspan" in txt else html.escape(txt)}</text>'); return s
    def sub(s, x, y, base, sub, c="#fff", size=24): return s.t(x, y, f'{base}<tspan font-size="{size*.62:.0f}" dy="5">{sub}</tspan>', size, c, 500, it=True)
    def c(s, x, y, r, fill, stroke=None): s.o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke or fill}" stroke-width="2.4"/>'); return s
    def b(s, x, y, w, h, fill="#fff", stroke=INK, dash=False, rx=4): s.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="2" {"stroke-dasharray=\"6 5\"" if dash else ""}/>'); return s
    def box(s, x, y, w, h, title, lines=(), fill="#fff", stroke=INK, tc=INK, mono=False, size=17):
        s.b(x, y, w, h, fill, stroke); n = len(lines); y0 = y + h/2 + 6 - n*11
        s.t(x+w/2, y0, title, size, tc, 700, mono=mono)
        for i, l in enumerate(lines): s.t(x+w/2, y0+23+i*20, l, 14.5, tc if tc != INK else MUTED)
        return s
    def ar(s, x1, y1, x2, y2, c=INK, w=2.2, dash=False):
        a = math.atan2(y2-y1, x2-x1); k = 11; ex, ey = x2-math.cos(a)*k*.8, y2-math.sin(a)*k*.8
        s.o.append(f'<line x1="{x1}" y1="{y1}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{c}" stroke-width="{w}" {"stroke-dasharray=\"6 5\"" if dash else ""}/>')
        p = " ".join(f"{x2-k*math.cos(a+d):.1f},{y2-k*math.sin(a+d):.1f}" for d in (-.42, .42)); s.o.append(f'<polygon points="{x2},{y2} {p}" fill="{c}"/>'); return s
    def save(s):
        body = f'<svg viewBox="0 0 {s.w} {s.h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(s.alt)}" style="width:100%;min-width:{min(s.w,620)}px;height:auto;font-family:\'Schibsted Grotesk\',system-ui,sans-serif">' + "".join(s.o) + "</svg>"
        open(f"assets/diagrams/_{s.n}.qmd", "w").write(f'```{{=html}}\n<div class="diagram" style="overflow-x:auto">{body}</div>\n```\n')

d = D("hmm-dag", 900, 300, "Graph of a hidden Markov model: a chain of hidden states, each emitting one observation")
xs = [200, 370, 540, 800]
for i, x in enumerate(xs):
    lab = ["1", "2", "3", "n"][i]; d.c(x, 85, 36, B).sub(x-4, 93, "z", lab); d.b(x-36, 200, 72, 60, INK, INK).sub(x-4, 238, "x", lab); d.ar(x, 123, x, 198)
d.ar(60, 85, 162, 85); d.t(108, 70, "δ", 22, R, it=True)
for a, b in ((200, 370), (370, 540)): d.ar(a+38, 85, b-38, 85); d.t((a+b)/2, 70, "Γ", 22, R, it=True)
d.ar(578, 85, 640, 85); d.t(670, 91, "…", 26); d.ar(700, 85, 762, 85); d.t(670, 236, "…", 26)
d.t(226, 168, "λ", 22, R, it=True).t(20, 130, "Hidden", 17, B, 700, "start").t(20, 236, "Observed", 17, INK, 700, "start"); d.save()

d = D("bayes-dag", 900, 420, "Bayesian hidden Markov model: hyperparameters point to lambda and Gamma, which point to states and counts")
d.b(330, 20, 130, 46, MIST, MIST).t(395, 50, "α (Dirichlet)", 16).b(330, 354, 130, 46, MIST, MIST).t(395, 384, "a, b (Gamma)", 16)
d.c(200, 105, 34, "#fff", R).t(200, 113, "Γ", 26, R, it=True).c(200, 300, 34, "#fff", R).t(200, 308, "λ", 26, R, it=True)
d.ar(330, 50, 233, 90, R).ar(330, 376, 233, 318, R)
for i, x in enumerate([400, 560, 720]):
    lab = ["t−1", "t", "t+1"][i]; d.c(x, 165, 36, B).sub(x-6, 173, "z", lab, size=22); d.b(x-36, 262, 72, 54, INK, INK).sub(x-6, 296, "x", lab, size=22); d.ar(x, 203, x, 260)
d.ar(310, 165, 362, 165).ar(438, 165, 522, 165).ar(598, 165, 682, 165).ar(758, 165, 820, 165).ar(236, 110, 366, 150, R, 1.8).ar(236, 300, 362, 292, R, 1.8)
d.t(20, 60, "Parameters", 17, R, 700, "start").t(20, 82, "now random", 15, MUTED, 500, "start").t(830, 230, "Data", 17, INK, 700, "start"); d.save()

d = D("method-map", 1000, 470, "Map of estimation methods: maximum likelihood, posterior sampling, approximation, and special-purpose methods")
d.box(370, 14, 260, 66, "Likelihood L(θ)", ["the forward algorithm"], INK, INK, "#fff")
cols = [(14, "Maximise it", B, [("Direct maximisation", "nlm, optim"), ("EM / Baum–Welch", "closed-form steps"), ("Online EM", "streaming data")]),
        (264, "Sample the posterior", R, [("Metropolis–Hastings", "needs only L"), ("Gibbs + FFBS", "conjugate updates"), ("HMC / NUTS", "needs the gradient"), ("Particle MCMC", "L estimated, not exact")]),
        (514, "Approximate it", A, [("Variational Bayes", "optimise a bound"), ("Laplace", "a normal at the mode"), ("Stochastic gradients", "very long series")]),
        (764, "Go around it", G, [("Moments, spectral", "match summaries"), ("Composite likelihood", "pairs of points"), ("ABC", "simulate and compare")])]
for x, t, c, items in cols:
    d.ar(500, 82, x+111, 122, c); d.box(x, 124, 222, 44, t, [], c, c, "#fff" if c != A else INK)
    for i, (n, s) in enumerate(items): d.box(x, 180+i*70, 222, 60, n, [s], "#fff", c, size=16)
d.save()

d = D("gibbs-cycle", 900, 250, "The Gibbs cycle alternates between drawing states and drawing parameters")
d.box(40, 70, 300, 110, "Draw the states z", ["given λ and Γ", "forward filter, backward sample"], B, B, "#fff").box(560, 70, 300, 110, "Draw λ and Γ", ["given z", "Gamma and Dirichlet draws"], R, R, "#fff")
d.ar(342, 95, 558, 95).ar(558, 155, 342, 155).t(450, 82, "counts and transitions", 15.5, MUTED).t(450, 182, "new parameters", 15.5, MUTED).t(450, 230, "One lap is one iteration", 15.5, INK, 600); d.save()

d = D("rcpp-pipeline", 1000, 230, "From C++ source to an R function: export tag, generated wrapper, compiler, shared library, R function")
it = [("add.cpp", ["your C++ and", "the export tag"], INK), ("Attributes", ["writes the glue", "between R and C++"], R), ("Compiler", ["g++ or clang", "makes machine code"], R), ("add.so", ["shared library", "(.dll on Windows)"], R), ("add(2, 3)", ["an ordinary", "R function"], B)]
for i, (t, l, c) in enumerate(it):
    d.box(10+i*200, 50, 170, 104, t, l, c, c, "#fff", mono=i in (0, 3, 4))
    if i < 4: d.ar(182+i*200, 102, 208+i*200, 102)
d.b(204, 30, 582, 146, "none", MUTED, True).t(495, 208, "sourceCpp() does these three steps for you", 16, MUTED, 600); d.save()

d = D("sexp", 1000, 300, "An R numeric vector is a header followed by contiguous doubles; NumericVector holds a pointer to it")
d.box(20, 40, 170, 60, "x", ["name in R"], B, B, "#fff", mono=True).box(20, 180, 170, 74, "NumericVector v", ["object in C++"], R, R, "#fff", size=15, mono=True)
d.b(320, 100, 220, 74, MIST, INK).t(430, 130, "Header", 17, INK, 700).t(430, 154, "type REALSXP, length 5", 14.5, MUTED)
for i, v in enumerate(["3.1", "4.1", "5.9", "2.6", "5.3"]): d.b(540+i*84, 100, 84, 74).t(582+i*84, 144, v, 20, INK, 700).t(582+i*84, 204, f"v[{i}]", 16, R, 500, mono=True)
d.ar(192, 74, 318, 120, B).ar(192, 214, 318, 156, R).t(750, 82, "contiguous doubles, 8 bytes each", 15.5, MUTED).t(750, 236, "C++ counts from zero", 15.5, MUTED); d.save()

d = D("range", 900, 190, "A half-open iterator range: begin points at the first element, end points one past the last")
for i, v in enumerate(["7", "2", "9", "4"]): d.b(170+i*120, 50, 120, 60).t(230+i*120, 88, v, 22, INK, 700)
d.b(650, 50, 120, 60, "#fff", LINE, True).t(710, 86, "not yours", 15, MUTED).ar(230, 160, 230, 114, B).t(230, 180, "begin()", 16, B, 700, mono=True).ar(710, 160, 710, 114, R).t(710, 180, "end()", 16, R, 700, mono=True).t(230, 34, "first element", 15, MUTED).t(710, 34, "one past the last", 15, MUTED); d.save()

d = D("stack-heap", 900, 300, "Stack objects are destroyed at the end of their scope and release the heap memory they own")
d.b(30, 50, 360, 220, MIST, LINE).b(500, 50, 370, 220, MIST, LINE).t(50, 38, "Stack: freed when the scope ends", 16, INK, 700, "start").t(520, 38, "Heap: lives until released", 16, INK, 700, "start")
d.box(55, 75, 310, 48, "double total = 0", [], "#fff", INK, mono=True, size=15.5).box(55, 140, 310, 48, "std::vector<double> v", [], "#fff", B, B, True, 15.5).box(55, 205, 310, 48, "std::unique_ptr<Model> m", [], "#fff", R, R, True, 15.5)
for i in range(6): d.b(540+i*48, 140, 48, 48, "#fff", B)
d.box(540, 205, 200, 48, "Model object", [], "#fff", R, R).ar(367, 164, 538, 164, B).ar(367, 229, 538, 229, R); d.save()

d = D("hier-dag", 900, 330, "Hierarchical model: population parameters, group effects, data")
d.c(380, 45, 32, "#fff", R).t(380, 53, "μ", 24, R, it=True).c(520, 45, 32, "#fff", R).t(520, 53, "τ", 24, R, it=True)
for i, x in enumerate([180, 330, 480, 720]):
    lab = "123J"[i]; d.c(x, 170, 32, B).sub(x-4, 177, "θ", lab, size=22).b(x-32, 250, 64, 54, INK, INK).sub(x-4, 284, "y", lab, size=22); d.ar(x, 203, x, 248); d.ar(380, 78, x-8, 140, R, 1.5).ar(520, 78, x+8, 140, R, 1.5)
d.t(600, 176, "…", 26).t(20, 52, "Population", 17, R, 700, "start").t(20, 176, "Groups", 17, B, 700, "start").t(20, 284, "Data", 17, INK, 700, "start"); d.save()

d = D("workflow", 1000, 210, "Bayesian workflow: model, prior predictive check, fit, diagnose, posterior predictive check, compare, and loop back")
for i, (t, s, c) in enumerate([("Build", "likelihood, prior", INK), ("Prior check", "simulate from prior", B), ("Fit", "MCMC or VB", R), ("Diagnose", "R-hat, ESS", R), ("Data check", "posterior predictive", B), ("Compare", "LOO, bridge", INK)]):
    d.box(6+i*166, 30, 146, 74, t, [s], c, c, "#fff", size=16)
    if i < 5: d.ar(153+i*166, 67, 171+i*166, 67)
d.o.append(f'<path d="M 910 106 V 160 H 80 V 116" fill="none" stroke="{MUTED}" stroke-width="2.2" stroke-dasharray="6 5"/>'); d.ar(80, 125, 80, 107, MUTED).t(495, 188, "Revise the model and go round again", 16, MUTED, 600); d.save()
