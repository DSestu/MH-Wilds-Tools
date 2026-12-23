//! Usage: wilds-save-export <data001Slot.bin> <out.json> [steamid64]

use ree_lib::save::SaveOptions;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if !(3..=4).contains(&args.len()) {
        eprintln!("usage: {} <data001Slot.bin> <out.json> [steamid64]", args[0]);
        std::process::exit(2);
    }
    let (first_id, count) = match args.get(3) {
        Some(id) => (id.parse().expect("steamid64 must be a number"), 1),
        None => (SaveOptions::STEAM_ID_BASE, u32::MAX as u64),
    };
    let save = std::fs::read(&args[1]).expect("could not read the save");
    let gear = wilds_save_export::read_gear(save, first_id, count).expect("could not decode the save").expect("wrong steamid64");
    // written to a file, not stdout: ree-lib prints its decryption log to stdout
    std::fs::write(&args[2], serde_json::to_string_pretty(&gear).unwrap()).expect("could not write output");
}
