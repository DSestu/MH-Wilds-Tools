//! Reads owned talismans, jewels, Gogma weapons and saved equipment sets from a Monster Hunter Wilds Steam save.
//! Runs in the browser (see build_web.sh) and as a command (main.rs). Never writes the save.
//! Names are in French, like data/*.parquet. They come from names.json, built by make_names.py.

use ree_lib::save::{SaveFile, SaveOptions, game::Game, types::{Class, FieldValue}};
use serde_json::{Value, json};

const CATEGORY_WEAPON: i64 = 1; // Tens digit of Category_Gender
const CATEGORY_AMULET: i64 = 21; // Category_Gender value of talismans in the equipment box

type Result<T> = std::result::Result<T, String>;

fn int(v: &FieldValue) -> Result<i64> {
    Ok(match v {
        FieldValue::Enum(e) => e.as_i64(),
        FieldValue::S8(x) => *x as i64,
        FieldValue::U8(x) => *x as i64,
        FieldValue::S16(x) => *x as i64,
        FieldValue::U16(x) => *x as i64,
        FieldValue::S32(x) => *x as i64,
        FieldValue::U32(x) => *x as i64,
        FieldValue::S64(x) => *x,
        FieldValue::U64(x) => *x as i64,
        _ => return Err("not an integer".into()),
    })
}

fn field<'a>(c: &'a Class, name: &'a str) -> Result<&'a FieldValue> {
    c.get_value(name).ok_or_else(|| format!("missing field {name}"))
}

fn number(c: &Class, name: &str) -> Result<i64> {
    int(field(c, name)?).map_err(|e| format!("{name}: {e}"))
}

fn array<'a>(c: &'a Class, name: &'a str) -> Result<&'a [FieldValue]> {
    match field(c, name)? {
        FieldValue::Array(a) => Ok(&a.values),
        _ => Err(format!("{name} is not an array")),
    }
}

fn classes<'a>(c: &'a Class, name: &'a str) -> Result<Vec<&'a Class>> {
    Ok(array(c, name)?.iter().filter_map(|v| if let FieldValue::Class(c) = v { Some(&**c) } else { None }).collect())
}

fn ints<const N: usize>(c: &Class, name: &str) -> Result<[i64; N]> {
    let values = array(c, name)?.iter().map(int).collect::<Result<Vec<_>>>()?;
    values.try_into().map_err(|_| format!("{name} does not hold {N} values"))
}

fn class<'a>(c: &'a Class, name: &'a str) -> Result<&'a Class> {
    match field(c, name)? {
        FieldValue::Class(c) => Ok(c),
        _ => Err(format!("{name} is not a class")),
    }
}

/// An item newer than names.json still shows up, under a name no game data has
fn named(name: &Value, kind: &str, id: impl std::fmt::Display) -> String {
    name.as_str().map_or_else(|| format!("{kind} {id}"), str::to_string)
}

fn talisman(names: &Value, c: &Class) -> Result<Value> {
    let amulet_type = number(c, "FreeVal0")?;
    let name = named(&names["talismans"][amulet_type.to_string()], "Talisman", amulet_type);
    // random-skill talismans pack skills (level*1000 + skill id) and slots in BowgunCustomizeId;
    // fixed ones leave it at -1 (FreeVal1 is not a reliable flag: some fixed ones have it at 1)
    let [a, b, c, s] = ints(c, "BowgunCustomizeId")?;
    let skills: Vec<Value> = [a, b, c].iter().filter(|&&s| s > 0)
        .map(|&s| json!({ "name": named(&names["skills"][(s % 1000).to_string()], "Talent", s % 1000), "level": s / 1000 })).collect();
    if skills.is_empty() {
        return Ok(json!({ "name": name, "random": false }));
    }
    // slots = lvl1*1000 + lvl2*100 + lvl3*10 + (non-zero if slot 1 is a weapon slot: 1 or 3)
    let slots: Vec<Value> = [s / 1000, (s / 100) % 10, (s / 10) % 10].iter().enumerate().filter(|(_, l)| **l > 0)
        .map(|(i, l)| json!({ "level": l, "type": if i == 0 && s % 10 != 0 { "weapon" } else { "armor" } })).collect();
    Ok(json!({ "name": name, "random": true, "skills": skills, "slots": slots }))
}

/// The pair of skills rolled on a Gogma Artian weapon: a 3-digit index into the artian table, one digit
/// in the tens of each 3-digit creation bonus. Plain Artian weapons have 0 there.
fn skill_pair(weapon: &Class) -> Result<i64> {
    let bonus = number(weapon, "BonusByCreating")?;
    let digit = |n: u32| bonus / 1000i64.pow(n) % 1000 / 10 % 10;
    Ok(digit(2) * 100 + digit(1) * 10 + digit(0))
}

fn artian_skills(names: &Value, weapon: &Class) -> Result<Vec<Value>> {
    Ok(names["artian"][skill_pair(weapon)?.to_string()].as_array().into_iter().flatten()
        .map(|skill| json!({ "name": skill, "level": 1 })).collect())
}

/// With the raw ids that data/gogma.json lists
fn gogma(names: &Value, c: &Class) -> Result<Option<Value>> {
    if number(c, "Category_Gender")? / 10 != CATEGORY_WEAPON || number(c, "BonusByCreating")? <= 0 || number(c, "FreeVal5")? != 1 {
        return Ok(None);
    }
    let kind = number(c, "FreeVal0")?;
    Ok(Some(json!({
        "weapon_class": named(&names["weapons"][kind.to_string()]["class"], "Type", kind),
        "weapon_id": number(c, "FreeVal1")?, "skill_type": skill_pair(c)?,
    })))
}

fn jewels(names: &Value, c: &Class) -> Result<Vec<String>> {
    let ids: [i64; 3] = ints(c, "EquipmentAccessoryIdArray")?;
    Ok(ids.iter().filter(|&&id| id >= 0).map(|id| named(&names["jewels"][id.to_string()], "Joyau", id)).collect())
}

fn equipment_set(names: &Value, set: &Class, equip_box: &[&Class]) -> Result<Value> {
    let param = class(set, "_MysetParam")?;
    let FieldValue::String(name) = field(param, "MysetName")? else { return Err("MysetName is not a string".into()) };
    let name = String::from_utf16_lossy(&name.0);
    let ids = |c: &Class| Ok::<_, String>((number(c, "FreeVal0")?, number(c, "FreeVal1")?));
    // Where each piece sat in the box when the set was saved. The set itself lacks what is
    // specific to one item (transcendence, Artian skills), so read it there if it is still the same item
    let index = array(class(param, "_EquipIndex")?, "Index")?;
    let boxed = |i: usize, piece: &Class| -> Result<Option<&Class>> {
        let at = index.get(i).map(int).transpose()?.and_then(|at| usize::try_from(at).ok());
        let Some(found) = at.and_then(|at| equip_box.get(at)) else { return Ok(None) };
        Ok((ids(found)? == ids(piece)?).then_some(*found))
    };
    // Fixed order: weapon, head, body, arms, waist, legs, talisman, second weapon, then others
    let pieces = classes(set, "_MysetEquipWork")?;
    let used = |i: usize| -> Result<Option<&Class>> {
        let Some(&piece) = pieces.get(i) else { return Ok(None) };
        Ok((number(piece, "IsNone")? == 0 && number(piece, "Category")? >= 0).then_some(piece))
    };

    let mut out = json!({ "name": name.trim_end_matches('\0'), "weapon": null, "armor": [], "talisman": null });
    if let Some(c) = used(0)? {
        let (kind, id) = ids(c)?;
        let kind = &names["weapons"][kind.to_string()];
        let weapon = &kind["items"][id.to_string()];
        out["weapon"] = json!({
            "weapon_class": named(&kind["class"], "Type", id), "id": weapon[0].as_i64().unwrap_or(-1),
            "name": named(&weapon[1], "Arme", id), "jewels": jewels(names, c)?,
            "skills": boxed(0, c)?.map(|b| artian_skills(names, b)).transpose()?.unwrap_or_default(),
        });
    }
    let mut armor = vec![];
    for (i, piece) in ["Tête", "Torse", "Bras", "Taille", "Jambes"].iter().enumerate() {
        let Some(c) = used(i + 1)? else { continue };
        let (series, part) = ids(c)?;
        let transcended = boxed(i + 1, c)?.map(|b| number(b, "FreeVal5")).transpose()? == Some(1);
        armor.push(json!({
            "piece": piece, "name": named(&names["armor"][series.to_string()][part.to_string()], "Armure", series),
            "transcended": transcended, "jewels": jewels(names, c)?,
        }));
    }
    out["armor"] = json!(armor);
    if let Some(c) = used(6)? {
        out["talisman"] = talisman(names, c)?;
        out["talisman"]["jewels"] = json!(jewels(names, c)?);
    }
    Ok(out)
}

/// `{"steam_id": "…", "hunters": […]}`. The key is the owner's SteamID64, searched for from
/// `first_id` over `count` ids. None if it is not among them.
pub fn read_gear(save: Vec<u8>, first_id: u64, count: u64) -> Result<Option<Value>> {
    if save.len() < 256 {
        return Err("file too short".into()); // The library slices the end of the file unchecked
    }
    let mut options = SaveOptions::new(Game::MHWILDS).brute_force(first_id, count);
    let save = match SaveFile::read_save(save, &mut options) {
        Ok(save) => save,
        Err(_) if options.id == Some(0) => return Ok(None), // How the library says "key not found"
        Err(e) => return Err(e.to_string()),
    };
    let root = save.fields.iter().map(|(_, c)| c).find(|c| c.get_value("_Data").is_some()).ok_or("no _Data in save")?;
    let names: Value = serde_json::from_str(include_str!("../names.json")).map_err(|e| e.to_string())?;

    let mut hunters = vec![];
    for (slot, hunter) in classes(root, "_Data")?.into_iter().enumerate() {
        let equip = class(hunter, "_Equip")?;
        let equip_box = classes(equip, "_EquipBox")?;
        let (mut talismans, mut gogmas) = (vec![], vec![]);
        for c in &equip_box {
            gogmas.extend(gogma(&names, c)?);
            if number(c, "Category_Gender")? == CATEGORY_AMULET {
                talismans.push(talisman(&names, c)?);
            }
        }
        let mut owned = vec![];
        for c in classes(equip, "_AccessoryBox")? {
            let (id, count) = (number(c, "ID")?, number(c, "Num")?);
            if count > 0 {
                owned.push(json!({ "name": named(&names["jewels"][id.to_string()], "Joyau", id), "count": count }));
            }
        }
        let mut sets = vec![];
        for c in classes(equip, "_EquipMySet")? {
            if number(class(c, "_MysetParam")?, "IsEmpty")? == 0 {
                sets.push(equipment_set(&names, c, &equip_box)?);
            }
        }
        if !talismans.is_empty() || !owned.is_empty() {
            hunters.push(json!({ "save_slot": slot, "talismans": talismans, "jewels": owned, "gogma": gogmas, "sets": sets }));
        }
    }
    // As text: JavaScript numbers cannot hold a SteamID64
    Ok(Some(json!({ "steam_id": options.id.map(|id| id.to_string()), "hunters": hunters })))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn read_save(save: Vec<u8>, first_id: u64, count: u64) -> std::result::Result<Option<String>, String> {
    Ok(read_gear(save, first_id, count)?.map(|gear| gear.to_string()))
}
