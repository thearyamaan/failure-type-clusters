import pytest

from maths_text import tidy


@pytest.mark.parametrize("text, shown", [
    ("So $x = 3$ and $y$.", r"So \(x = 3\) and \(y\)."),
    ("Total = $1200 + $60\nTotal = $1,260", "Total = $1200 + $60\nTotal = $1,260"),
    ("It costs $5 and then $x$ more.", r"It costs $5 and then \(x\) more."),
    ("He pays $3.96.\n\nSo \\[\\frac{$3.96}{11}\\]", "He pays $3.96.\n\nSo \\[\\frac{\\$3.96}{11}\\]"),
    ("$$x^2$$ is \\(x\\)", "\\[x^2\\] is \\(x\\)"),
    (r"$2^4^{\frac{1}{4}}$", r"\({2^{4}}^{\frac{1}{4}}\)"),
    (r"a wage of \$265", "a wage of $265"),
    (r"$\$5 + \$6 = \$11$", r"\(\$5 + \$6 = \$11\)"),
    (r"\(r = 0.07 \text{ (7% as a decimal)}\)", r"\(r = 0.07 \text{ (7\% as a decimal)}\)"),
    ("no maths at all", "no maths at all"),
])
def test_tidy(text, shown):
    assert tidy(text) == shown


@pytest.mark.parametrize("text, shown", [
    (r"a salary of $\$$1,200 with 5$\%$ commission. For $\$$25,000", r"a salary of $1,200 with 5% commission. For $25,000"),
    (r"the value of $ : 8[6^2]\div8 + 3$.", r"the value of \( : 8[6^2]\div8 + 3\)."),
    (r"Add $x$ $y$ and \[z\]", r"Add \(x\) \(y\) and \[z\]"),
    (r"If $$x^2 = 4,$$ find $x$2.", r"If \[x^2 = 4,\] find \(x\)2."),
    (r"costs $\$5$ or \$6", r"costs \(\$5\) or $6"),
])
def test_tidy_a_problem(text, shown):
    assert tidy(text, problem=True) == shown
