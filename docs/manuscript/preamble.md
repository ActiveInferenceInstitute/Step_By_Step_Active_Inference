# PDF typesetting

Headings use the guide's chapter numbering. Equations, figures, and tables use native typesetting counters.

```latex
\usepackage{graphicx}
\usepackage{needspace}
\usepackage{titlesec}
\setmainfont{texgyrepagella-regular.otf}[
  BoldFont=texgyrepagella-bold.otf, ItalicFont=texgyrepagella-italic.otf,
  BoldItalicFont=texgyrepagella-bolditalic.otf]
\setsansfont{texgyreheros-regular.otf}[
  BoldFont=texgyreheros-bold.otf, ItalicFont=texgyreheros-italic.otf,
  BoldItalicFont=texgyreheros-bolditalic.otf]
\setmathfont{texgyrepagella-math.otf}
\definecolor{CompanionInk}{HTML}{111111}
\definecolor{CompanionAccent}{HTML}{9B0D0D}
\titleformat{\section}{\Large\sffamily\bfseries\color{CompanionInk}}{\thesection}{1em}{}
\titleformat{\subsection}{\large\sffamily\bfseries\color{CompanionInk}}{\thesubsection}{1em}{}
\setcounter{secnumdepth}{0}
\hypersetup{colorlinks=true,linkcolor=CompanionAccent,citecolor=CompanionAccent,urlcolor=CompanionAccent}
\date{{\small\sffamily Reference tutorial DOI \href{https://doi.org/{{REFERENCE_DOI}}}{\nolinkurl{{{REFERENCE_DOI}}}}\\[0.2em]{{LICENSE_LINE}}}}
```
