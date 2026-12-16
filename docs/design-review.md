# Design review of the demo

The demo is meant to read like a printed page rather than a dashboard, so the visual
language borrows from book typography: EB Garamond for display and generated text,
Inter for interface labels, a warm paper background and a single deep red accent.
Reference points were the Penguin Classics covers, the layout of *The Pudding* essays and
the Distill journal's figures.

## What was reviewed

The three views (Write, Attention, The model) were reviewed against usability, visual
hierarchy, consistency and accessibility.

## Changes made after the review

| Finding | Severity | Change |
|---|---|---|
| The preset prompts lived inside the form, so picking one did not update the text box until the form was submitted | High | Presets moved to `st.pills` outside the form; a callback writes the prompt straight away |
| Nothing showed while text was being generated | Medium | Generation runs inside a "Writing…" spinner |
| The attention heatmap used a stock red palette that did not match the accent or the README figure | Medium | The scale now runs from the paper colour to the accent red |
| The most interesting head was hard to find among 16 combinations | Medium | A shortcut button jumps to layer 2, head 4, the line-break head |
| The model view used a Markdown table with an empty header row | Low | Replaced with a two-column definition list styled to the page |
| The heatmap could reach 720 px and overflow a phone screen | Low | Cell size reduced and the chart capped at 600 px |

## Second pass, on the live app

Checked in Chrome on the deployed app at 1280 px wide.

| Finding | Change |
|---|---|
| The preset row ran out of room in the narrow left column, so "Blank page" was cut off | Shorter labels: Romeo, Juliet, Citizen, Richard, Blank |
| Altair hid every other character on the heatmap axes to avoid overlap | Every label is drawn, at 10 px with a little padding |

The line-break head shows clearly on the live app: after each newline, every row puts its weight on that newline.

## Accessibility

Contrast ratios against the paper background (`#faf8f4`):

| Pair | Ratio | WCAG AA |
|---|---|---|
| Ink `#1c1b19` | 16.2 : 1 | pass |
| Muted `#6b665e` | 5.4 : 1 | pass |
| Accent `#8a2b2b` | 8.0 : 1 | pass |

All interactive elements are native Streamlit widgets, so keyboard focus and screen
reader labels come for free. Whitespace characters in the heatmap axes are shown as
visible symbols (␣ ↵ ⇥) so they can be read.
