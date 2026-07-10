"""Build pepdb without maxit: pass .cif directly to prepare_pdb."""
from pathlib import Path
from loguru import logger
import pandas as pd
from peppcbench.multiprocess import OrderedTaskProcessor
from peppcbench.preprocess import prepare_pdb
import traceback
import sys

logger.remove()
logger.add(sys.stdout, level="INFO")


def build_task_args_list(df: pd.DataFrame, target_dir: Path):
    arg_list = []
    for _, row in df.iterrows():
        job_name = row.get("job_name")
        pdb_id = row.get("pdb_id")
        job_dir = target_dir / job_name
        arg_list.append(
            {
                "job_name": job_name,
                "pdb_id": pdb_id,
                "job_dir": job_dir,
                "peptide_chains": row.get("peptide_chains"),
                "protein_chains": row.get("protein_chains"),
            }
        )
    return arg_list


def process_task(task_args: dict):
    try:
        job_name = task_args["job_name"]
        pdb_id = task_args["pdb_id"]
        job_dir = task_args["job_dir"]
        peptide_chains = task_args["peptide_chains"]
        protein_chains = task_args["protein_chains"]

        cif_path = job_dir / f"{pdb_id}.cif"
        if not cif_path.exists():
            logger.error(f"CIF not found: {cif_path}")
            return False

        # prepare_pdb handles .cif directly via pdb_fromcif (no maxit needed)
        prepare_pdb(
            pdb_path=cif_path,
            peptide_chains=peptide_chains,
            protein_chains=protein_chains,
            force_write=False,
        )
        logger.info(f"Done: {job_name}")
    except Exception as e:
        logger.error(f"Error processing {task_args.get('job_name')}: {e}")
        traceback.print_exc()
        return False
    return True


if __name__ == "__main__":
    job_list_path = Path("./job_list.csv")
    target_dir = Path("./pepdb")
    num_workers = 8

    df = pd.read_csv(job_list_path)
    args_list = build_task_args_list(df, target_dir)
    task_processor = OrderedTaskProcessor(
        task_function=process_task,
        num_workers=num_workers,
    )
    task_processor.execute_tasks(args_list)
