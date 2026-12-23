//! Export owned talismans, jewels and Gogma weapons from a Monster Hunter Wilds Steam save.
//!
//! Usage: wilds-save-export <data001Slot.bin> <steamid64> <assets/mhwilds dir> <out.json>
//! The assets dir comes from the ree-save-editor release zip (enumsmhwilds.json,
//! enums_mappings_mhwilds.json, combined_msgs.json). Names are in French, like data/*.parquet.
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

struct Text { enums: Value, mappings: Value, msgs: Value }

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
    let packed: Vec<i64> = match field(c, "BowgunCustomizeId") {
        FieldValue::Array(a) => a.values.iter().map(int).collect(),
        v => panic!("BowgunCustomizeId is not an array: {v:?}"),
    };
    if packed[..3].iter().any(|&s| s > 0) {
        let skills: Vec<Value> = packed[..3].iter().filter(|&&s| s > 0).map(|&s| {
            json!({ "name": t.mapped("app.HunterDef.Skill", s % 1000), "level": s / 1000, "skill_id": s % 1000 })
        }).collect();
        // slots = lvl1*1000 + lvl2*100 + lvl3*10 + (1 if slot 1 is a weapon slot)
        let s = packed[3];
        let slots: Vec<Value> = [s / 1000, (s / 100) % 10, (s / 10) % 10].iter().enumerate().filter(|(_, l)| **l > 0)
            .map(|(i, l)| json!({ "level": l, "type": if i == 0 && s % 10 == 1 { "weapon" } else { "armor" } })).collect();
        out["random"] = json!(true);
        out["skills"] = json!(skills);
        out["slots"] = json!(slots);
    } else {
        out["random"] = json!(false);
    }
    out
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
    let t = Text { enums: load("enumsmhwilds.json"), mappings: load("enums_mappings_mhwilds.json"), msgs: load("combined_msgs.json") };

    let mut opts = SaveOptions::new(Game::MHWILDS).id(args[2].parse().expect("steamid64 must be a number"));
    let save = SaveFile::load(&args[1], &mut opts).expect("could not decrypt save (wrong steamid?)");
    let root = save.fields.iter().map(|(_, c)| c).find(|c| c.get_value("_Data").is_some()).expect("no _Data in save");

    let mut hunters = vec![];
    for (slot, hunter) in classes(root, "_Data").into_iter().enumerate() {
        let FieldValue::Class(equip) = field(hunter, "_Equip") else { panic!("_Equip is not a class") };
        let talismans: Vec<Value> = classes(equip, "_EquipBox").into_iter()
            .filter(|c| int(field(c, "Category_Gender")) == CATEGORY_AMULET)
            .map(|c| talisman(&t, c)).collect();
        let jewels: Vec<Value> = classes(equip, "_AccessoryBox").into_iter()
            .filter(|c| int(field(c, "Num")) > 0)
            .map(|c| { let id = int(field(c, "ID")); json!({ "name": t.jewel(id), "id": id, "count": int(field(c, "Num")) }) })
            .collect();
        let gogma: Vec<Value> = classes(equip, "_EquipBox").into_iter().filter_map(|c| gogma(&t, c)).collect();
        if !talismans.is_empty() || !jewels.is_empty() {
            hunters.push(json!({ "save_slot": slot, "talismans": talismans, "jewels": jewels, "gogma": gogma }));
        }
    }
    // written to a file, not stdout: ree-lib prints its decryption log to stdout
    std::fs::write(&args[4], serde_json::to_string_pretty(&json!({ "hunters": hunters })).unwrap()).expect("could not write output");
}
