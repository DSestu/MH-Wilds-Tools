//! Export owned talismans, jewels, Gogma weapons and saved equipment sets from a Monster Hunter Wilds Steam save.
//!
//! Usage: wilds-save-export <data001Slot.bin> <steamid64> <assets/mhwilds dir> <out.json>
//! The assets dir comes from the ree-save-editor release zip (enumsmhwilds.json,
//! enums_mappings_mhwilds.json, combined_msgs.json). Names are in French, like data/*.parquet.
//! artian_skills.json is ArtianSkillGroupData.user.3 from github.com/dzxrly/MHWS-in-json.
//! Read-only: the save file is never written.

use ree_lib::save::{SaveFile, SaveOptions, game::Game, types::{Class, FieldValue}};
use serde_json::{Value, json};

const LANG_FR: usize = 2;
const CATEGORY_WEAPON: i64 = 1; // tens digit of Category_Gender
const CATEGORY_AMULET: i64 = 21; // Category_Gender value of talismans in the equipment box

fn int(v: &FieldValue) -> i64 {
    match v {
        FieldValue::Enum(e) => e.as_i64(),
        FieldValue::S8(x) => *x as i64,
        FieldValue::U8(x) => *x as i64,
        FieldValue::S16(x) => *x as i64,
        FieldValue::U16(x) => *x as i64,
        FieldValue::S32(x) => *x as i64,
        FieldValue::U32(x) => *x as i64,
        FieldValue::S64(x) => *x,
        FieldValue::U64(x) => *x as i64,
        _ => panic!("not an integer: {v:?}"),
    }
}

fn field<'a>(c: &'a Class, name: &'a str) -> &'a FieldValue {
    c.get_value(name).unwrap_or_else(|| panic!("missing field {name}"))
}

fn classes<'a>(c: &'a Class, name: &'a str) -> Vec<&'a Class> {
    match field(c, name) {
        FieldValue::Array(a) => a.values.iter().filter_map(|v| if let FieldValue::Class(c) = v { Some(&**c) } else { None }).collect(),
        v => panic!("{name} is not an array: {v:?}"),
    }
}

fn ints(c: &Class, name: &str) -> Vec<i64> {
    match field(c, name) {
        FieldValue::Array(a) => a.values.iter().map(int).collect(),
        v => panic!("{name} is not an array: {v:?}"),
    }
}

fn class<'a>(c: &'a Class, name: &'a str) -> &'a Class {
    match field(c, name) {
        FieldValue::Class(c) => c,
        v => panic!("{name} is not a class: {v:?}"),
    }
}

struct Text { enums: Value, mappings: Value, msgs: Value, artian: Value }

impl Text {
    fn enum_name(&self, ty: &str, v: i64) -> Option<&str> { self.enums[ty][v.to_string()].as_str() }
    fn guid_text(&self, guid: &str) -> Option<String> { self.msgs["msgs"][guid]["content"][LANG_FR].as_str().map(str::to_string) }
    fn mapped(&self, ty: &str, v: i64) -> Option<String> {
        self.guid_text(self.mappings[ty][self.enum_name(ty, v)?].as_str()?)
    }
    fn jewel(&self, id: i64) -> Option<String> {
        // jewels have no guid mapping: their msg is named Accessory_ACC_<fixed id>, "m" for negatives
        let name = self.enum_name("app.EquipDef.ACCESSORY_ID", id)?;
        let fixed: i64 = self.enums["app.EquipDef.ACCESSORY_ID_Fixed"][name].as_str()?.parse().ok()?;
        let key = if fixed < 0 { format!("Accessory_ACC_m{}", -fixed) } else { format!("Accessory_ACC_{fixed}") };
        self.msgs["msgs"].as_object()?.values().find(|m| m["name"] == key.as_str())?["content"][LANG_FR].as_str().map(str::to_string)
    }
}

fn talisman(t: &Text, c: &Class) -> Value {
    let amulet_type = int(field(c, "FreeVal0"));
    let mut out = json!({ "name": t.mapped("app.ArmorDef.AmuletType", amulet_type), "amulet_type": amulet_type });
    // random-skill talismans pack skills (level*1000 + skill id) and slots in BowgunCustomizeId;
    // fixed ones leave it at -1 (FreeVal1 is not a reliable flag: some fixed ones have it at 1)
    let packed = ints(c, "BowgunCustomizeId");
    if packed[..3].iter().any(|&s| s > 0) {
        let skills: Vec<Value> = packed[..3].iter().filter(|&&s| s > 0).map(|&s| {
            json!({ "name": t.mapped("app.HunterDef.Skill", s % 1000), "level": s / 1000, "skill_id": s % 1000 })
        }).collect();
        // slots = lvl1*1000 + lvl2*100 + lvl3*10 + (non-zero if slot 1 is a weapon slot: 1 or 3)
        let s = packed[3];
        let slots: Vec<Value> = [s / 1000, (s / 100) % 10, (s / 10) % 10].iter().enumerate().filter(|(_, l)| **l > 0)
            .map(|(i, l)| json!({ "level": l, "type": if i == 0 && s % 10 != 0 { "weapon" } else { "armor" } })).collect();
        out["random"] = json!(true);
        out["skills"] = json!(skills);
        out["slots"] = json!(slots);
    } else {
        out["random"] = json!(false);
    }
    out
}

/// The two skills rolled on a Gogma Artian weapon: a 3-digit index into artian_skills.json, one digit
/// in the tens of each 3-digit creation bonus. Plain Artian weapons have 0 there and get none.
fn artian_skills(t: &Text, weapon: &Class) -> Vec<Value> {
    let bonus = int(field(weapon, "BonusByCreating"));
    let digit = |n: i64| bonus / 1000i64.pow(n as u32) % 1000 / 10 % 10;
    let index = digit(2) * 100 + digit(1) * 10 + digit(0);
    t.artian[index.to_string()].as_array().into_iter().flatten()
        .map(|skill| json!({ "name": t.guid_text(t.mappings["app.HunterDef.Skill"][skill.as_str().unwrap()].as_str().unwrap()), "level": 1 }))
        .collect()
}

fn equipment_set(t: &Text, set: &Class, equip_box: &[&Class]) -> Value {
    let param = class(set, "_MysetParam");
    let FieldValue::String(name) = field(param, "MysetName") else { panic!("MysetName is not a string") };
    let name = String::from_utf16_lossy(&name.0);
    // Where each piece sat in the box when the set was saved. The set itself lacks what is
    // specific to one item (transcendence, Artian skills), so read it there if it is still the same item
    let index = ints(class(param, "_EquipIndex"), "Index");
    let ids = |c: &Class| (int(field(c, "FreeVal0")), int(field(c, "FreeVal1")));
    let boxed = |i: usize, piece: &Class| usize::try_from(index[i]).ok().and_then(|at| equip_box.get(at)).filter(|b| ids(b) == ids(piece)).copied();
    // Fixed order: weapon, head, body, arms, waist, legs, talisman, second weapon, then others
    let pieces = classes(set, "_MysetEquipWork");
    let used = |i: usize| pieces.get(i).copied().filter(|p| int(field(p, "IsNone")) == 0 && int(field(p, "Category")) >= 0);
    let jewels = |c: &Class| ints(c, "EquipmentAccessoryIdArray").into_iter().filter(|&id| id >= 0).map(|id| t.jewel(id)).collect::<Vec<_>>();

    let weapon = used(0).map(|c| {
        let (kind, id) = ids(c);
        let class = t.enum_name("app.WeaponDef.TYPE", kind).expect("unknown weapon type");
        let pascal: String = class.split('_').map(|w| w[..1].to_string() + &w[1..].to_lowercase()).collect();
        let ty = format!("app.WeaponDef.{pascal}Id");
        let fixed = t.enum_name(&ty, id).and_then(|n| t.enums[format!("{ty}_Fixed")][n].as_str()?.parse::<i64>().ok());
        json!({
            "weapon_class": class, "id": fixed, "name": t.mapped(&ty, id), "jewels": jewels(c),
            "skills": boxed(0, c).map(|b| artian_skills(t, b)).unwrap_or_default(),
        })
    });
    let armor: Vec<Value> = ["Tête", "Torse", "Bras", "Taille", "Jambes"].iter().enumerate().filter_map(|(i, piece)| {
        let c = used(i + 1)?;
        let (series, part) = ids(c);
        let key = format!("{}{}", t.enum_name("app.ArmorDef.SERIES", series)?, t.enum_name("app.ArmorDef.ARMOR_PARTS", part)?);
        let transcended = boxed(i + 1, c).is_some_and(|b| int(field(b, "FreeVal5")) == 1);
        Some(json!({
            "piece": piece, "name": t.guid_text(t.mappings["app.ArmorDef.SpecificPiece"][key].as_str()?),
            "transcended": transcended, "jewels": jewels(c),
        }))
    }).collect();
    let talisman = used(6).map(|c| {
        let mut out = talisman(t, c);
        out["jewels"] = json!(jewels(c));
        out
    });
    json!({ "name": name.trim_end_matches('\0'), "weapon": weapon, "armor": armor, "talisman": talisman })
}

/// Gogma weapons, with the skill pair as the raw id that data/gogma.json lists.
fn gogma(t: &Text, c: &Class) -> Option<Value> {
    let creating = int(field(c, "BonusByCreating"));
    if int(field(c, "Category_Gender")) / 10 != CATEGORY_WEAPON || creating <= 0 || int(field(c, "FreeVal5")) != 1 {
        return None;
    }
    // the game hides the pair id in the tens digit of each of the three production bonuses
    let digit = |power: u32| (creating / 10i64.pow(power)) % 10;
    Some(json!({
        "weapon_class": t.enum_name("app.WeaponDef.TYPE", int(field(c, "FreeVal0"))),
        "weapon_id": int(field(c, "FreeVal1")),
        "skill_type": digit(7) * 100 + digit(4) * 10 + digit(1),
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: {} <data001Slot.bin> <steamid64> <assets/mhwilds dir> <out.json>", args[0]);
        std::process::exit(2);
    }
    let load = |f: &str| -> Value { serde_json::from_slice(&std::fs::read(format!("{}/{f}", args[3])).expect(f)).expect(f) };
    let t = Text { enums: load("enumsmhwilds.json"), mappings: load("enums_mappings_mhwilds.json"), msgs: load("combined_msgs.json"), artian: serde_json::from_str(include_str!("../artian_skills.json")).expect("artian_skills.json") };

    let mut opts = SaveOptions::new(Game::MHWILDS).id(args[2].parse().expect("steamid64 must be a number"));
    let save = SaveFile::load(&args[1], &mut opts).expect("could not decrypt save (wrong steamid?)");
    let root = save.fields.iter().map(|(_, c)| c).find(|c| c.get_value("_Data").is_some()).expect("no _Data in save");

    let mut hunters = vec![];
    for (slot, hunter) in classes(root, "_Data").into_iter().enumerate() {
        let equip = class(hunter, "_Equip");
        let equip_box = classes(equip, "_EquipBox");
        let talismans: Vec<Value> = equip_box.iter()
            .filter(|c| int(field(c, "Category_Gender")) == CATEGORY_AMULET)
            .map(|c| talisman(&t, c)).collect();
        let jewels: Vec<Value> = classes(equip, "_AccessoryBox").into_iter()
            .filter(|c| int(field(c, "Num")) > 0)
            .map(|c| { let id = int(field(c, "ID")); json!({ "name": t.jewel(id), "id": id, "count": int(field(c, "Num")) }) })
            .collect();
        let sets: Vec<Value> = classes(equip, "_EquipMySet").into_iter()
            .filter(|c| int(field(class(c, "_MysetParam"), "IsEmpty")) == 0)
            .map(|c| equipment_set(&t, c, &equip_box)).collect();
        let gogma: Vec<Value> = equip_box.iter().filter_map(|c| gogma(&t, c)).collect();
        if !talismans.is_empty() || !jewels.is_empty() {
            hunters.push(json!({ "save_slot": slot, "talismans": talismans, "jewels": jewels, "gogma": gogma, "sets": sets }));
        }
    }
    // written to a file, not stdout: ree-lib prints its decryption log to stdout
    std::fs::write(&args[4], serde_json::to_string_pretty(&json!({ "hunters": hunters })).unwrap()).expect("could not write output");
}
