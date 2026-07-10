"""
Extract protein sequences from job_info.json for each job and write
one JSON per job into input_json_folder/, in AlphaFold3 dialect format.

Format reference: /data/kelsey/code/agent/claudata/outputs/extract/7WMC.json
"""
from pathlib import Path
import json
import pandas as pd
from loguru import logger
import sys

logger.remove()
logger.add(sys.stdout, level="INFO")


def process_job(job_dir: Path, job_name: str, protein_chains: str, output_dir: Path):
    info_path = job_dir / "job_info.json"
    if not info_path.exists():
        logger.warning(f"{job_name}: job_info.json not found, skipping")
        return False

    job_info = json.loads(info_path.read_text())
    prot_chain_ids = protein_chains.split(":")

    sequences = []
    for chain_id in prot_chain_ids:
        chain_info = job_info.get(chain_id)
        if chain_info is None:
            logger.warning(f"{job_name}: chain {chain_id} not in job_info")
            continue
        sequences.append({
            "protein": {
                "id": chain_id,
                "sequence": chain_info["sequence"],
                "modifications": []
            }
        })

    if not sequences:
        logger.warning(f"{job_name}: no protein sequences found")
        return False

    out = {
        "name": job_name,
        "sequences": sequences,
        "modelSeeds": [10],
        "dialect": "alphafold3",
        "version": 1
    }

    out_path = output_dir / f"{job_name}.json"
    out_path.write_text(json.dumps(out, indent=4))
    return True


if __name__ == "__main__":
    job_list_path = Path("./job_list.csv")
    target_dir = Path("./pepdb")
    output_dir = Path("./input_json_folder")
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(job_list_path)
    ok, fail = 0, 0
    for _, row in df.iterrows():
        try:
            result = process_job(
                job_dir=target_dir / row["job_name"],
                job_name=row["job_name"],
                protein_chains=row["protein_chains"],
                output_dir=output_dir,
            )
            if result:
                ok += 1
            else:
                fail += 1
        except Exception as e:
            logger.error(f"Error in {row['job_name']}: {e}")
            fail += 1

    logger.info(f"Done: {ok} ok, {fail} failed")
    logger.info(f"Output: {output_dir.resolve()}")
