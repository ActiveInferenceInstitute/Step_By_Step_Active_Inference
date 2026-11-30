```{=latex}
\Needspace{0.70\textheight}
```

# Notation {#notation .unnumbered}

State time and observation time have different meanings. For the main generative model, write the prior in {{NOTATION_STATE_PRIOR}}, map states to observations with {{NOTATION_LIKELIHOOD}}, and map each state and control to a next-state distribution with {{NOTATION_TRANSITION}}. The same registry supplies this glossary and the notation used in the lessons.

| Symbol | Meaning |
|:------|:-----------------------------------------------------------|
{{NOTATION_ROWS}}

: Symbols used in the guide. The observation time marks the evidence available. The state time marks the point in the trajectory under inference. For learned categorical arrays, {{NOTATION_LIKELIHOOD}} and {{NOTATION_STATE_PRIOR}} denote probabilities and {{NOTATION_CONCENTRATIONS}} track evidence. Letters outside this table, such as an epoch index or a sample count, are defined where a chapter uses them. Equations count states, outcomes, decisions and epochs from 1. In traces and compiled models, fields ending in `_index` and positions in GNN arrays count from 0, while summary columns such as `exact_smoother_state_1` count from 1. {#tbl:notation}
