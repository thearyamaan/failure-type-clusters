"""Make LaTeX safe to show in the labelling pages. Only how it looks changes, never what it says."""

import re

MARKED = r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|"
# In a problem from the dataset, dollar signs always come in pairs and money is written \$.
IN_PROBLEMS = re.compile(r"(?<!\\)\$((?:\\.|[^$\\])+?)\$|" + MARKED + r"(?!)", re.S)
# The model also writes money as a lone $. It's only maths if it closes the way maths does: something
# straight after the first $, something straight before the last one, and no digit straight after that.
IN_SOLUTIONS = re.compile(MARKED + r"(?<!\\)\$(?![\s$])((?:\\[^(\[]|\n(?!\s*\n)|[^$\\\n])+?)(?<!\s)\$(?!\d)", re.S)


def tidy(text, problem=False):
    """Return the text with all its maths in \\[ \\] or \\( \\), and every dollar sign outside it as plain money."""
    def show(found):
        display, inline = (found.group(2) or found.group(3), found.group(1) or found.group(4)) if problem else (
            found.group(1) or found.group(2), found.group(3) or found.group(4))
        maths = display or inline
        if maths in (r"\$", r"\%"):
            return maths[1]  # $\$$5 is a longer way to write $5
        maths = re.sub(r"(?<!\\)([$%])", r"\\\1", maths)
        maths = re.sub(r"(\w|\))\^(\w|\{[^{}]*\})(?=\^)", r"{\1^{\2}}", maths)  # 2^4^3 is an error in LaTeX
        return f"\\[{maths}\\]" if display else f"\\({maths}\\)"

    parts, end = [], 0
    for found in (IN_PROBLEMS if problem else IN_SOLUTIONS).finditer(text):
        parts += [text[end:found.start()].replace("\\$", "$"), show(found)]
        end = found.end()
    return "".join(parts) + text[end:].replace("\\$", "$")
