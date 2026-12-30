import argparse
import glob
from pathlib import Path
import os
import json

from experiment_manager import ExperimentManager
from src.utils.io import load_config, write_multi_model_pdb
from src.utils.process_pipeline_inputs.preprocess_nmr_inputs import main as preprocess_nmr_inputs
from src.utils.process_pipeline_inputs.preprocess_nmr_inputs import (
    main_from_custom_inputs as preprocess_custom_nmr_inputs,
)
from src.utils.process_pipeline_inputs.preprocess_nmr_inputs import normalize_chain_specification
from src.metrics.nmr_metrics import run_nmr_metrics

RELAXED_SUFFIX = "_colab_relaxed.pdb"


def relaxed_files_in_model_order(verbose_directory):
    """
    Relaxed ensemble members, ordered by their diffusion sample index.

    Filenames look like "{identifier}_{i}_hyd_added_colab_relaxed.pdb". The identifier
    may itself contain underscores, so the index is taken as the last underscore-
    separated token before the generated suffixes.
    """
    files = glob.glob(os.path.join(verbose_directory, f"*{RELAXED_SUFFIX}"))

    def model_index(path):
        stem = os.path.basename(path)
        for suffix in ("_hyd_added" + RELAXED_SUFFIX, RELAXED_SUFFIX):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        try:
            return (0, int(stem.rsplit("_", 1)[-1]))
        except (ValueError, IndexError):
            # Unparseable name: keep it, but sort it after the well-formed ones.
            return (1, 0)

    return sorted(files, key=lambda p: (model_index(p), p))

def read_infer_conf(filename):
    """
    Read custom inference configuration file
    """
    path = Path(filename).expanduser().resolve()
    try:
        with path.open() as handle:
            jobs = json.load(handle)
    except (OSError, ValueError) as error:
        raise OSError(f"Cannot read inference configuration file: {path}")
        
    if not isinstance(jobs, list):
        raise ValueError("Invalid configuration file must be a JSON list.")
    
    if any(not isinstance(job, dict) for job in jobs):
        raise ValueError("Invalid configuration file each job must be a JSON object.")
    
    if any("name" not in job or "sequences" not in job for job in jobs):
        raise ValueError("Invalid configuration file missing required definitions.")
    
    for job in jobs:
        if any(not isinstance(entity, dict) for entity in job["sequences"]):
            raise ValueError("Invalid configuration file each sequence entity definition must be a JSON object.")
        if any(len(entity) != 1 for entity in job["sequences"]):
            raise ValueError("Invalid configuration file each sequence entity must be defined individually.")
        
        bonds = job.get("covalent_bonds", [])
        if not isinstance(bonds, list) or any(not isinstance(bond, dict) for bond in bonds):
            raise ValueError("Invalid configuration file covalent bonds is a list of JSON objects.")
    return jobs

def main():
    parser = argparse.ArgumentParser(
        description="NMR-guided structure ensemble generation.",
        epilog=(
            "Two input modes:\n"
            "  (1) deposited entry:  run_nmr.py 1u0p\n"
            "  (2) custom restraints: run_nmr.py --conformation_id my_conf_A "
            "--sequence GYIP... --restraints my_restraints.csv"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'pdb_id',
        type=str,
        nargs='?',
        default=None,
        help="PDB ID to fetch restraints, coordinates and sequence for. Omit when using --conformation_id.",
    )
    parser.add_argument(
        '--conformation_id',
        type=str,
        default=None,
        help="Identifier for a custom run, used for output naming instead of a PDB ID. Requires --sequence and --restraints.",
    )
    parser.add_argument(
        '--sequences',
        nargs='+',
        default=None,
        help="One-letter sequence per unique chain (custom mode). Use --counts for copies of each.",
    )
    parser.add_argument(
        '--counts',
        nargs='+',
        type=int,
        default=None,
        help="Number of copies of each entry in --sequences. Defaults to 1 each.",
    )
    parser.add_argument(
        '--sequence_types',
        nargs='+',
        default=None,
        help="Molecule type per entry in --sequences: proteinChain, rnaSequence or dnaSequence. Defaults to all proteinChain.",
    )
    parser.add_argument(
        '--sequence',
        type=str,
        default=None,
        help="Single-chain shorthand for --sequences (custom mode).",
    )
    parser.add_argument(
        '--restraints',
        type=str,
        default=None,
        help="Path to restraints: a .csv in the documented schema, or a .str/.mr NMR-STAR file to convert (custom mode).",
    )
    parser.add_argument(
        '--reference_pdb',
        type=str,
        default=None,
        help="Optional reference structure (custom mode). When given, metrics include the MD comparison row.",
    )
    parser.add_argument(
        '--start_residue_from',
        type=int,
        default=None,
        help=(
            "Residue number that the FIRST residue of --sequences carries in your restraint "
            "file. Default 1, i.e. the restraint numbering already matches the sequence. "
            "Set this when restraints use author numbering (e.g. 157 for a construct whose "
            "sequence starts at 1); output PDBs are then written in that same numbering."
        ),
    )
    parser.add_argument("--inference-conf-file", type=str, default=None, 
                        help="Custom inference configuration JSON file")
    parser.add_argument('--input_directory', type=str, required=False, default="nmr_pipeline_inputs")
    parser.add_argument('--output_directory', type=str, required=False, default="nmr_pipeline_outputs")
    parser.add_argument('--model_weights_path', type=str, default=os.environ.get("AF3_MODEL_WEIGHTS"), help="Path to the downloaded AF3 model weights.")
    parser.add_argument('--wandb_key', type=str, required=False, default=None)
    parser.add_argument('--wandb_project', type=str, required=False, default=None)
    parser.add_argument('--methyl_rdc_file', type=str, required=False, default=None)
    parser.add_argument('--amide_rdc_file', type=str, required=False, default=None)
    parser.add_argument('--amide_relax_file', type=str, required=False, default=None)
    parser.add_argument('--methyl_relax_file', type=str, required=False, default=None)
    parser.add_argument('--device', type=str, required=False, default="cuda:0")
    parser.add_argument("--denoising-devices", nargs="+", default=None, 
                        help=("GPUs used to denoise ensemble members concurrently. "
                              "The first must match --device. "
                              "Example: cuda:0 cuda:1 cuda:2 cuda:3"))
    parser.add_argument(
        '--run-receipts',
        action='store_true',
        default=False,
        help='Write SHA-256 chained run receipts for post-hoc verification',
    )
    parser.add_argument(
        '--deterministic-mode',
        action='store_true',
        default=False,
        help='Stricter deterministic path + run receipts (seed_experiment still always runs)',
    )
    parser.add_argument("--diffusion-steps", type=int, default=None, 
                        help="Set the number of diffusion sampling steps.")
    parser.add_argument("--bond-length-loss-weight", type=float, default=None, 
                        help="Set the weight of the combined bond-length/collision penalty.")
    parser.add_argument("--bond-length-only", action="store_true", 
                        help="Exclude collision calculations from the bond-length loss component.")
    parser.add_argument("--disable-guidance", action="store_true", 
                        help="Run diffusion sampling without experimental or structural guidance.")
    parser.add_argument("--ligand-intra-bond-weight", type=float, default=None, 
                        help="Override the internal ligand bond-length penalty weight.")
    parser.add_argument("--ligand-intra-angle-weight", type=float, default=None, 
                        help="Override the internal ligand angle penalty weight.")
    parser.add_argument("--ligand-covalent-bond-weight", type=float, default=None,
                        help="Override the automatic protein-ligand covalent bond penalty weight.")
    parser.add_argument("--protein-bond-weight", type=float, default=None, 
                        help=("Override the protein-only covalent bond-length penalty weight. "
                              "Zero to disable it and if omitted then default value from the config is used."))
    
    args = parser.parse_args()
    
    if args.diffusion_steps is not None and args.diffusion_steps < 2:
        parser.error("--diffusion-steps must be at least 2.")
        
    if args.bond_length_loss_weight is not None:
        import math
        
        if not math.isfinite(args.bond_length_loss_weight) or args.bond_length_loss_weight < 0:
            parser.error("--bond-length-loss-weight must be finite and nonnegative.")

    if args.sequence is not None and args.sequences is not None:
        parser.error("Use either --sequence (single chain) or --sequences (one or more), not both.")
    sequences = args.sequences if args.sequences is not None else (
        [args.sequence] if args.sequence is not None else None
    )

    custom_flags = {
        '--conformation_id': args.conformation_id,
        '--sequences/--sequence': sequences,
        '--restraints': args.restraints,
    }
    supplied = {flag: value for flag, value in custom_flags.items() if value is not None}

    for flag, value in (('--counts', args.counts), ('--sequence_types', args.sequence_types),
                        ('--start_residue_from', args.start_residue_from)):
        if value is not None and sequences is None:
            parser.error(f"{flag} requires --sequences (or --sequence).")
    if args.start_residue_from is not None and args.start_residue_from < 1:
        parser.error("--start_residue_from must be >= 1 (it is a residue number, 1-based).")

    if args.pdb_id is not None and supplied:
        parser.error(
            f"Cannot combine the pdb_id positional argument with {', '.join(sorted(supplied))}. "
            f"Use either a deposited PDB ID or a full custom specification, not both."
        )
    if args.pdb_id is None and not supplied:
        parser.error(
            "Nothing to run. Supply either a pdb_id positional argument, or all of "
            "--conformation_id, --sequences and --restraints."
        )
    if args.pdb_id is None:
        missing = sorted(set(custom_flags) - set(supplied))
        if missing:
            parser.error(
                f"Custom mode needs all of --conformation_id, --sequences and --restraints; "
                f"missing: {', '.join(missing)}."
            )
    if args.pdb_id is not None and args.reference_pdb is not None:
        parser.error(
            "--reference_pdb only applies to custom mode; in PDB ID mode the deposited "
            "structure is fetched automatically."
        )
        
    # Validate the chain specification before any file or network access, so a bad flag
    # combination fails immediately rather than behind a download or a missing-file error.
    if sequences is not None:
        try:
            chain_entries, total_chains = normalize_chain_specification(
                sequences, counts=args.counts, sequence_types=args.sequence_types
            )
        except ValueError as error:
            parser.error(str(error))
        print(
            f"Chain specification: {len(chain_entries)} unique sequence(s), "
            f"{total_chains} chain(s) total."
        )

    # Prepare config file
    if args.pdb_id is not None:
        config_file_path = preprocess_nmr_inputs(
            args.pdb_id, args.input_directory, args.output_directory, args.wandb_key,
            args.wandb_project, args.methyl_rdc_file, args.amide_rdc_file,
            args.amide_relax_file, args.methyl_relax_file,
        )
    else:
        config_file_path = preprocess_custom_nmr_inputs(
            args.conformation_id, sequences, args.restraints, args.input_directory,
            args.output_directory, args.wandb_key, args.wandb_project,
            reference_pdb=args.reference_pdb,
            counts=args.counts, sequence_types=args.sequence_types,
            start_residue_from=args.start_residue_from,
            methyl_rdc_file=args.methyl_rdc_file, amide_rdc_file=args.amide_rdc_file,
            amide_relax_file=args.amide_relax_file, methyl_relax_file=args.methyl_relax_file,
        )

    # Loading the config file and merging it with the arguments
    config = load_config(config_file_path)
    if args.disable_guidance:
        config.general.apply_diffusion_guidance = False
    if args.bond_length_only:
        config.loss_function.bond_collision_enabled = False
    if args.diffusion_steps is not None:
        config.model_manager.diffusion_N = args.diffusion_steps
    
    if args.bond_length_loss_weight is not None:
        config.loss_function.bond_length_loss_weight = args.bond_length_loss_weight
    
    print(f"Performing Diffusion steps: {config.model_manager.diffusion_N}", flush=True)
    print(f"Bond-length/collision loss weight: {config.loss_function.bond_length_loss_weight}", flush=True)
    
    # ligands and/or covalent bonds
    if args.inference_conf_file:
        try:
            custom_user_config_inputs = read_infer_conf(args.inference_conf_file)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        for job in custom_user_config_inputs:
            ligands = [entity["ligand"] for entity in job["sequences"] if "ligand" in entity]
            # check ligands
            for index, ligand in enumerate(ligands):
                specification = ligand.get("ligand")
                count = ligand.get("count", 1)
                if not isinstance(specification, str) or not specification:
                    parser.error(f"Ligand {index} is missing 'ligand' definition.")
                if type(count) is not int or count < 1:
                    parser.error(f"Ligand {index}'s 'count' must be at least 1.")
                ligand["count"] = count
                
                if specification.startswith("FILE_"):
                    path = Path(specification[5:]).expanduser().resolve()
                    if not path.is_file():
                        parser.error(f"Ligand {index}'s file not found at {path}")
                    ligand["ligand"] = f"FILE_{path}"
            
            covalent_bonds = job.get("covalent_bonds", [])
            
            config.protein.ligands = ligands
            config.protein.covalent_bonds = covalent_bonds
    # Update model weights path in config
    if args.model_weights_path is not None:
        model_weights_path = Path(args.model_weights_path).expanduser().resolve()
        config.model_manager.model_checkpoint_path = str(model_weights_path)
    # Confirm that model weights exist
    if not Path(config.model_manager.model_checkpoint_path).exists():
        raise FileNotFoundError(f"NMR-AF3) Model weights not found: {config.model_manager.model_checkpoint_path}\n"
                "Provide it with --model_weights_path or set AF3_MODEL_WEIGHTS.")

    for setting in ("ligand_intra_bond_weight", "ligand_intra_angle_weight", "ligand_covalent_bond_weight"):
        value = getattr(args, setting)
        if value is not None:
            setattr(config.loss_function, setting, value)
    
    print("Effective guidance enabled:", config.general.apply_diffusion_guidance, flush=True)

    if args.protein_bond_weight is not None:
        config.loss_function.protein_bond_weight = args.protein_bond_weight

    config.general.denoising_devices = args.denoising_devices
    # Seeding the experiment (unchanged baseline reproducibility)
    ExperimentManager.seed_experiment(config.general.seed)

    # Running the experiment
    pipeline = ExperimentManager(
        config,
        args.device,
        run_receipts=args.run_receipts or args.deterministic_mode,
        deterministic_mode=args.deterministic_mode,
    )
    print(f"Predicted samples: {config.general.batch_size}")
    print(f"Guidance enabled: {config.general.apply_diffusion_guidance}")
    pipeline.run()
    
    if getattr(config.protein, "ligands", None):
        print("Ligand-containing prediction complete. "
              "Skipping postprocessing: metrics, hydrogenation, "
              "relaxation, and relaxed-ensemble assembly.")
        return

    # Metrics!
    identifier = config.protein.pdb_id
    output_directory = os.path.join(config.general.output_folder, config.general.name)
    diffusion_directory = os.path.join(output_directory, "diffusion_process")
    metrics_results_path = os.path.join(diffusion_directory, f"{identifier}_metrics.csv")
    metrics_error = None
    try:
        run_nmr_metrics(
            pdb_output_folder=output_directory,
            md_file=config.protein.reference_pdb,
            restraint_file=config.loss_function.nmr_loss_function.reference_nmr,
            add_hydrogen=True,
            relax_colabfold=True,
            results_path=metrics_results_path,
            additional_protein_files=None,
            order_params_files=None,
            noe=True,
            order_params=False,
            pdb_id=identifier,
            start_residue_from=getattr(config.protein, 'start_residue_from', 1) or 1,
        )
    except Exception as error:
        # Relaxed structures already exist, so still emit the ensemble below and re-raise
        # afterwards rather than losing the run's primary output to a metrics failure.
        metrics_error = error
        print(f'ERROR: metrics failed ({type(error).__name__}: {error})')

    # Collapse the relaxed ensemble into a single multi-model PDB. Per-structure files
    # and their hydrogenated/relaxed derivatives stay under diffusion_process/verbose/.
    verbose_directory = os.path.join(diffusion_directory, "verbose")
    relaxed_files = relaxed_files_in_model_order(verbose_directory)
    if relaxed_files:
        ensemble_path = write_multi_model_pdb(
            relaxed_files, os.path.join(diffusion_directory, f"{identifier}_ensemble.pdb")
        )
        print(f"Wrote {len(relaxed_files)}-model ensemble -> {ensemble_path}")
    else:
        print(
            f"WARNING: no relaxed structures found in {verbose_directory}; "
            f"skipped writing the merged ensemble."
        )

    if metrics_error is not None:
        raise metrics_error
    print(f"Metrics -> {metrics_results_path}")


if __name__ == "__main__":
    main()

# Metrics order parameter file format
#         "amide_relax": "pipeline_inputs/nmr_s_2/ubi_solution_S2.csv",
#         "amide_rdc": "pipeline_inputs/nmr_s_2/ubi_nh_rdc.csv",
#         "methyl_relax": "pipeline_inputs/nmr_s_2/ubi_methyl_relaxation.csv",
#         "methyl_rdc": "pipeline_inputs/nmr_s_2/ubi_methyl_rdc.csv"}
