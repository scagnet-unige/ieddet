"""Bipolar re-referencing of intracranial recordings and annotations.

Monopolar BIDS recordings are converted to bipolar pairs of successive contacts (pairs read from or
written to a mapping CSV), with the sidecars and the annotations converted to the bipolar channel
names.
"""
import os
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
import mne
import pandas as pd

def check_is_monopolar(raw: mne.io.Raw) -> bool:
    """Tests whether a recording is monopolar.

    A channel named like '<prefix><n>-<prefix><m>' is a bipolar derivation; the recording is
    monopolar when fewer than 20% of its channels are.

    Args:
        raw: Loaded or lazily read recording.

    Returns:
        True when the recording is considered monopolar.
    """
    ch_names = raw.ch_names
    pattern = re.compile(r"^(.+?)(\d+)-\1(\d+)$")
    bipolar_count = sum(1 for ch in ch_names if pattern.match(ch.strip()))
    return (bipolar_count / len(ch_names)) < 0.2

def extract_bipolar_pairs_and_save(ch_names: list[str], csv_path: str | Path, strict_successive: bool = True) -> tuple[list[str], list[str], list[str]]:
    """Builds bipolar pairs of adjacent contacts and saves the mapping to CSV.

    Channels named '<prefix><number>' are grouped by prefix (electrode) and sorted by contact
    number; each contact is paired with the next one of its electrode. Channels without a trailing
    number are ignored.

    Args:
        ch_names: Monopolar channel names.
        csv_path: Destination of the mapping CSV (columns anode, cathode, bipolar_name).
        strict_successive: Whether only contacts with consecutive numbers are paired.

    Returns:
        The anodes, the cathodes and the bipolar names ('anode-cathode') of the pairs.
    """
    groups = defaultdict(list)
    pattern = re.compile(r"^(.+?)\s*(\d+)$")
    
    for ch in ch_names:
        match = pattern.match(ch.strip())
        if match:
            prefix, num = match.groups()
            groups[prefix].append((int(num), ch))
            
    anodes, cathodes, bipolar_names = [], [], []
    
    for prefix, channels in groups.items():
        channels.sort(key=lambda x: x[0])
        for i in range(len(channels) - 1):
            anode_num, anode_ch = channels[i]
            cathode_num, cathode_ch = channels[i+1]
            
            if strict_successive and (cathode_num != anode_num + 1): continue
            
            anodes.append(anode_ch); cathodes.append(cathode_ch); bipolar_names.append(f"{anode_ch}-{cathode_ch}")
            
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['anode', 'cathode', 'bipolar_name'])
        for a, c, b in zip(anodes, cathodes, bipolar_names): writer.writerow([a, c, b])
            
    return anodes, cathodes, bipolar_names

def _parse_existing_bipolar(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Lists the bipolar derivations already present in a BIDS channels table.

    Args:
        df: channels.tsv table with a 'name' column.

    Returns:
        The anodes, cathodes and names of the channels named '<contact>-<contact>'.
    """
    pattern = re.compile(r"^(.+?\d+)-(.+?\d+)$")
    anodes, cathodes, bipolar_names = [], [], []
    for ch in df['name']:
        match = pattern.match(str(ch).strip())
        if match:
            anodes.append(match.group(1)); cathodes.append(match.group(2)); bipolar_names.append(ch)
    return anodes, cathodes, bipolar_names

def _generate_dynamic_bipolar(raw: mne.io.Raw, df: pd.DataFrame, csv_path: Path) -> tuple[list[str], pd.DataFrame]:
    """Generates bipolar pairs, applies the reference in place and builds the bipolar channels table.

    Annotation channels are excluded. Each bipolar row copies the metadata of its anode in df (type
    'SEEG' when the anode is not listed).

    Args:
        raw: Monopolar recording; loaded and modified in place.
        df: Monopolar channels.tsv table.
        csv_path: Destination of the mapping CSV.

    Returns:
        The bipolar channel names and their channels table; empty when no pair can be formed.
    """
    clean_channels = [ch for ch in raw.ch_names if 'Annotation' not in ch]
    gen_anodes, gen_cathodes, valid_bipolar = extract_bipolar_pairs_and_save(clean_channels, csv_path, strict_successive=True)
    
    if not valid_bipolar: return [], pd.DataFrame()
        
    raw.load_data()
    mne.set_bipolar_reference(raw, anode=gen_anodes, cathode=gen_cathodes, ch_name=valid_bipolar, drop_refs=True, copy=False)
    
    new_rows = []
    for anode, bipolar_ch in zip(gen_anodes, valid_bipolar):
        anode_data = df[df['name'] == anode]
        if not anode_data.empty:
            new_row = anode_data.iloc[0].copy(); new_row['name'] = bipolar_ch; new_rows.append(new_row)
        else: new_rows.append({'name': bipolar_ch, 'type': 'SEEG'})
            
    return valid_bipolar, pd.DataFrame(new_rows)

def _update_and_copy_sidecars(raw_dir: Path, output_dir: Path, sub_id: str, base_name: str, bids_derivative_name: str, bids_channels_name: str, df_bipolar: pd.DataFrame, channel_count: int) -> None:
    """Writes the bipolar channels TSV and updates or copies the BIDS sidecars.

    The _ieeg.json sidecar is copied with SEEGChannelCount set to channel_count; the coordinate
    system, electrodes table and channels JSON of the subject are copied when they exist.

    Args:
        raw_dir: Folder of the source recording.
        output_dir: Destination folder.
        sub_id: Subject entity (e.g. 'sub-01').
        base_name: Stem of the source recording (ending in '_ieeg').
        bids_derivative_name: Stem of the bipolar recording.
        bids_channels_name: Stem of the bipolar channels files.
        df_bipolar: Bipolar channels table.
        channel_count: Number of bipolar channels.
    """
    df_bipolar.to_csv(output_dir / f"{bids_channels_name}.tsv", sep='\t', index=False)
    
    ieeg_json_in = raw_dir / f"{base_name}.json"
    if ieeg_json_in.exists():
        with open(ieeg_json_in, 'r') as f: ieeg_dict = json.load(f)
        ieeg_dict["SEEGChannelCount"] = channel_count
        with open(output_dir / f"{bids_derivative_name}.json", 'w') as f: json.dump(ieeg_dict, f, indent=4)
            
    files_to_copy = [
        (raw_dir / f"{sub_id}_coordsystem.json", output_dir / f"{sub_id}_coordsystem.json"),
        (raw_dir / f"{sub_id}_electrodes.tsv", output_dir / f"{sub_id}_electrodes.tsv"),
        (raw_dir / f"{base_name.replace('_ieeg', '_channels')}.json", output_dir / f"{bids_channels_name}.json")
    ]
    for src, dst in files_to_copy:
        if src.exists(): shutil.copy2(src, dst)

def extract_bids_bipolar_only(raw_path: str | Path, tsv_path: str | Path, output_dir: str | Path, generate_if_missing: bool = True) -> None:
    """Extracts the bipolar channels of a BIDS EDF into a desc-bipolar derivative.

    When channels.tsv lists bipolar derivations, these channels are picked from the EDF and the
    mapping CSV is written. Otherwise, when generate_if_missing is set and the recording is
    monopolar, successive-contact pairs are generated. The result is exported as
    <stem with _desc-bipolar_ieeg>.edf with its channels table and sidecars; nothing is written when
    no bipolar channel can be obtained.

    Args:
        raw_path: Source EDF.
        tsv_path: channels.tsv of the source.
        output_dir: Destination folder (created when missing).
        generate_if_missing: Whether bipolar pairs are generated for monopolar recordings without
            listed derivations.

    Raises:
        ValueError: If the TSV lacks the 'name' column, or listed bipolar channels are absent from
            the EDF.
    """
    raw_path, tsv_path, output_dir = Path(raw_path), Path(tsv_path), Path(output_dir)
    df = pd.read_csv(tsv_path, sep='\t')
    if 'name' not in df.columns: raise ValueError(f"TSV {tsv_path.name} is missing the 'name' column.")
        
    os.makedirs(output_dir, exist_ok=True)
    base_name = raw_path.stem; sub_id = base_name.split('_')[0]
    
    bids_derivative_name = base_name.replace("_ieeg", "_desc-bipolar_ieeg")
    bids_channels_name = base_name.replace("_ieeg", "_desc-bipolar_channels")
    csv_path = output_dir / f"{base_name}_bipolar_mapping.csv"
    out_data_path = output_dir / f"{bids_derivative_name}.edf"
    
    raw = mne.io.read_raw_edf(raw_path, preload=False, verbose='ERROR')
    anodes, cathodes, bipolar_names = _parse_existing_bipolar(df)
    
    if bipolar_names:
        with open(csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['anode', 'cathode', 'bipolar_name'])
            for a, c, b in zip(anodes, cathodes, bipolar_names): writer.writerow([a, c, b])
                
        missing_channels = [ch for ch in bipolar_names if ch not in raw.ch_names]
        if missing_channels:
            raw.close(); raise ValueError(f"Missing from the EDF: {missing_channels}")
            
        valid_bipolar = bipolar_names
        raw.pick(valid_bipolar); raw.load_data()
        df_bipolar = df[df['name'].isin(valid_bipolar)]
    else:
        if not generate_if_missing: raw.close(); return
        if not check_is_monopolar(raw): raw.close(); return
            
        valid_bipolar, df_bipolar = _generate_dynamic_bipolar(raw, df, csv_path)
        if not valid_bipolar: raw.close(); return

    try:
        mne.export.export_raw(str(out_data_path), raw, fmt='edf', overwrite=True)
    finally: raw.close()

    _update_and_copy_sidecars(raw_path.parent, output_dir, sub_id, base_name, bids_derivative_name, bids_channels_name, df_bipolar, len(valid_bipolar))

def convert_annotations_to_bipolar(tsv_path: str | Path, mapping_csv_path: str | Path, output_tsv_path: str | Path) -> None:
    """Converts monopolar event annotations to bipolar channel names.

    An annotation marked on a monopolar contact is assigned to every bipolar channel using that
    contact as anode or cathode (OR logic); the bipolar names of every row are sorted and
    space-separated, and rows without channels get an empty field.

    Args:
        tsv_path: Annotation TSV with a 'chans' column of space-separated monopolar names.
        mapping_csv_path: Mapping CSV with the columns anode, cathode and bipolar_name.
        output_tsv_path: Destination TSV.
    """
    events = pd.read_csv(tsv_path, sep='\t')
    mapping = pd.read_csv(mapping_csv_path)

    mono_to_bipo = defaultdict(list)
    for _, row in mapping.iterrows():
        bipo_name = row['bipolar_name']
        mono_to_bipo[row['anode']].append(bipo_name)
        mono_to_bipo[row['cathode']].append(bipo_name)

    new_chans_list = []
    for raw_chans in events['chans']:
        if pd.isna(raw_chans):
            new_chans_list.append(""); continue
            
        mono_list = str(raw_chans).split()
        bipo_set = set()
        for mono in mono_list:
            if mono in mono_to_bipo: bipo_set.update(mono_to_bipo[mono])
        new_chans_list.append(" ".join(sorted(bipo_set)))

    events['chans'] = new_chans_list
    events.to_csv(output_tsv_path, sep='\t', index=False)
