import os

BASE_DIR = "/data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/integrated_automation/ternary"

# Create base directory if it doesn't exist
if not os.path.exists(BASE_DIR):
    os.makedirs(BASE_DIR)

comps = {
    "S72": {
        "test" : ["Mo36S72", "Mo30S72W6", "Mo24S72W12", "Mo18S72W18", "Mo12S72W24", "S72W36", "Mo7S72W29"],
        "train": ["Mo30S72W6", "Mo24S72W12", "Mo18S72W18", "Mo12S72W24", "Mo7S72W29"]
    },
    "W36": {
        "test": ["S13Se59W36", "S60Se12W36", "S48Se24W36", "S36Se36W36", "S24Se48W36", "S72W36", "Se72W36"],
        "train": ["S13Se59W36", "S60Se12W36", "S48Se24W36", "S36Se36W36", "S24Se48W36"]
    },
    "Se72": {
        "test" : ["Mo36Se72", "Mo30Se72W6", "Mo24Se72W12", "Mo18Se72W18", "Mo12Se72W24", "Se72W36", "Mo7Se72W29"],
        "train": ["Mo30Se72W6", "Mo24Se72W12", "Mo18Se72W18", "Mo12Se72W24", "Mo7Se72W29"]
    },
    "Mo36": {
        "test": ["Mo36S13Se59", "Mo36S60Se12", "Mo36S48Se24", "Mo36S36Se36", "Mo36S24Se48", "Mo36S72", "Mo36Se72"],
        "train": ["Mo36S13Se59", "Mo36S60Se12", "Mo36S48Se24", "Mo36S36Se36", "Mo36S24Se48"]
    },
}

for comp in comps:
    parent_dir = os.path.join(BASE_DIR, comp)
    if not os.path.exists(parent_dir):
        os.makedirs(parent_dir)
    
    test_comps = comps[comp]["test"]

    for train_comp in comps[comp]["train"]:
        child_dir = os.path.join(parent_dir, train_comp)
        if not os.path.exists(child_dir):
            os.makedirs(child_dir)
    
        job_script_path = os.path.join(child_dir, "run.sh")
        with open(job_script_path, "w") as job_file:
            job_file.write(f"""#!/bin/bash
#SBATCH --job-name={train_comp}
#SBATCH --output={train_comp}_%j.out
#SBATCH --error={train_comp}_%j.err
#SBATCH --partition=short            
#SBATCH --gres=gpu:1
#SBATCH --mem=32G            
#SBATCH --time=8:00:00

source /data/oums-ml-dft-md-good/nequip/bin/activate

cd /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/integrated_automation

python main.py \
    --mapper /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/utils/MoWSSe_allxyT_mapper.json \
    --input /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/training/MoWSSe_allxyT.extxyz \
    --base-dir {child_dir} \
    --chosen-comps {train_comp} \
    --test-comps {' '.join(test_comps)} \
    --subset-script /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/integrated_automation/create_subset.py
        """
)
# Mo36Se72 Mo30Se72W6 Mo24Se72W12 Mo18Se72W18 Mo12Se72W24 Se72W36 Mo7Se72W29
# Mo36S72 Mo30S72W6 Mo24S72W12 Mo18S72W18 Mo12S72W24 S72W36 Mo7S72W29
# Mo36S48Se24 Mo36S24Se48 Mo36S13Se59 Mo36S60Se12 Mo36S36Se36 Mo36S72 Mo36Se72
# S13Se59W36 S60Se12W36 S48Se24W36 S36Se36W36 S24Se48W36 S72W36 Se72W36