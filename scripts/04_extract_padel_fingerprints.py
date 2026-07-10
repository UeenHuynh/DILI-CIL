from pathlib import Path
from padelpy import padeldescriptor

DATA_DIR = Path("data")
FEATURE_DIR = Path("features")
LOG_DIR = Path("logs")

FEATURE_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

input_smi = DATA_DIR / "dilirank2_padel_input.smi"
output_csv = FEATURE_DIR / "dilirank2_padel_fingerprints_16092.csv"
# PaDEL's default config only enables PubchemFingerprinter (881 bits).
# This config turns on all 12 fingerprint types (total 16,092 bits).
config_xml = Path("scripts/config/all_fingerprints.xml")

if not input_smi.exists():
    raise FileNotFoundError("Không thấy data/dilirank2_padel_input.smi")
if not config_xml.exists():
    raise FileNotFoundError(f"Không thấy {config_xml}")

print("Running PaDEL fingerprints...")
print("Input:", input_smi)
print("Output:", output_csv)
print("Config:", config_xml)

padeldescriptor(
    mol_dir=str(input_smi),
    d_file=str(output_csv),
    descriptortypes=str(config_xml),
    fingerprints=True,
    removesalt=True,
    standardizenitro=True,
    standardizetautomers=True,
    detectaromaticity=True,
    retainorder=True,
    threads=4,
    maxruntime=60000,
    headless=True
)

print("Done.")
print(f"Saved: {output_csv}")
