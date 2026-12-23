# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Python backend (the existing OR-Tools solver) serving a custom web frontend, replacing Gradio. Runs locally and on a Hugging Face Docker Space. Frontend: plain HTML, CSS and JavaScript modules, no build step (see SPEC.md).

## Users

- The owner, a Monster Hunter Wilds player, on their own PC with their real talismans and jewels.
- Other hunters, on the public Hugging Face Space. A first-time visitor must get a build without reading instructions.

## Product Purpose

The user names the skills they want and a weapon. The solver returns the best full set: five armor pieces, one talisman and the jewels to place in each slot. The rebuild exists because the Gradio interface is ugly, not ergonomic and hard to understand.

## Positioning

Results come from an exact optimizer over the whole gear list, and can be limited to the talismans and jewels the hunter really owns, read from the game save.

## Capabilities and Constraints

- Wanted skills carry a target level (or maximum) and a priority.
- 167 skills in four types: armor (71), weapon (59), series (20), group (17), each with a description and per-level effects.
- 14 weapon classes; about 1,000 weapons.
- Skill explorer with one drawer per skill type, search, and one-click add.
- Own gear: a visitor runs one command, then pastes or drops the result into an input field. It is kept in their browser, sent to the server only while solving, never stored there.
- Quest reward list, filterable by item, carried over from the current app.
- Interface in French, like the data.
- Out of scope: accounts, build comparison, piece locking, English version.
- Phases: interface first, then the one-command Windows exporter.

## Brand Commitments

- Dark, one main screen: wanted skills on the left, resulting build as gear cards on the right.
- Original look: no Monster Hunter logos, artwork or copied game interface.

## Accessibility & Inclusion

No standard set by the user. Working baseline: WCAG AA contrast, full keyboard use, and skill types never told apart by colour alone.
