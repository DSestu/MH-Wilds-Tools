---
title: MH Wilds Armor Optimizer
emoji: 🎮
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Armor optimization tool for Monster Hunter Wilds
license: gpl-3.0
---

# Monster Hunter Wilds Armor Optimizer 🛡️

## Overview

A precise armor optimization tool for Monster Hunter Wilds that calculates the most efficient equipment combinations based on your desired skills.

## Core Features 🔧

- Skill selection and prioritization
- Equipment slot optimization
- Weapon-specific calculations
- Charm and decoration integration
- Complete loadourt solutions

## Setup

You will need `uv` to be installed.

Check here [the installation instructions.](https://docs.astral.sh/uv/getting-started/installation/)

## Run

### Run the app

```bash
uv run app
```

Then open <http://localhost:7860>.

To use your own talismans, jewels, Gogma weapons and saved sets, open "Mon équipement" and choose your save, `data001Slot.bin`. It is decoded in the browser and never sent.

The decoder is `tools/wilds_save_export` (Rust). After a game update, refresh its names with `make_names.py`, then rebuild the browser version with `build_web.sh`. It also runs as a command that writes `data/owned_gear.json`, which the app loads by itself.

### Run the tests

```bash
uv run pytest
```

### Run with Docker

This is what the Hugging Face Space runs.

```bash
docker build -t mh-wilds-tools .
docker run -p 7860:7860 mh-wilds-tools
```

### Run the scraper CLI

```bash
uv run scraper
scrape all # or specific dataset
```

## How It Works ⚙️

1. Select your desired skills
2. Set a target level and a priority for each skill
3. Choose your weapon
4. Get optimal armor combinations

## Technical Details 💻

Uses Google OR-Tools for:

- Equipment combination calculations
- Skill level optimization
- Slot efficiency maximization
- Special skill interaction handling

## Usage Guide 📖

1. Select skills from database
2. Set priorities and targets
3. Choose weapon type
4. Run optimization
5. View recommended loadout

## Output Format 📋

Results include:

- Full armor set (Head/Chest/Arms/Waist/Legs)
- Recommended charm
- Decoration placement
- Achieved skill levels

## License

GPL-3.0-or-later, see [LICENSE](LICENSE). Saves are read with [ree-save-editor](https://github.com/kvasszn/ree-save-editor) by kvasszn (GPL-3.0). The Artian skill table comes from [MHWS-in-json](https://github.com/dzxrly/MHWS-in-json).
