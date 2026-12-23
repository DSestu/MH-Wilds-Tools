---
title: MH Wilds Armor Optimizer
emoji: 🎮
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Armor optimization tool for Monster Hunter Wilds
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

To use your own talismans, jewels and Gogma weapons, copy the file written by `tools/wilds_save_export` to `data/owned_gear.json`, or import it from the "Mon équipement" button.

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
