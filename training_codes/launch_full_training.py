
import warnings
warnings.filterwarnings("ignore")

from sagemaker.core import image_uris
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import SourceCode, Compute, InputData, StoppingCondition
from sagemaker.core.shapes.shapes import OutputDataConfig

REGION = "ap-south-1"
ROLE_ARN = "arn:aws:iam::627073159692:role/Dehaze_Sage_Maker_ExecutionRole"
BUCKET = "dehaze-vansh-627073159692"
DATA_PREFIX = "reside-6k/train"
OUTPUT_PREFIX = "output"
INSTANCE_TYPE = "ml.g4dn.xlarge"

print("========================================")
print("SageMaker Dehazing - Full Training (SDK v3)")
print("========================================")

training_image = image_uris.retrieve(
    framework="pytorch",
    region=REGION,
    version="2.3",
    py_version="py311",
    image_scope="training",
    instance_type=INSTANCE_TYPE,
)
print("Training image:", training_image)

source_code = SourceCode(
    source_dir="sagemaker_source",        # small folder: training_sagemaker.py + lightdehazeNet.py + image_data_loader.py + requirements.txt
    entry_script="training_sagemaker.py",
    requirements="requirements.txt",      # installs scikit-image + opencv inside the container
    ignore_patterns=[".venv", "__pycache__", ".git"],
)

compute = Compute(
    instance_type=INSTANCE_TYPE,
    instance_count=1,
)

stopping_condition = StoppingCondition(
    max_runtime_in_seconds=28800,  # 8 hour safety cap (model is only saved at the end)
)

output_data_config = OutputDataConfig(
    s3_output_path=f"s3://{BUCKET}/{OUTPUT_PREFIX}",
)

model_trainer = ModelTrainer(
    training_image=training_image,
    role=ROLE_ARN,
    base_job_name="dehaze-train-30ep",
    source_code=source_code,
    compute=compute,
    stopping_condition=stopping_condition,
    output_data_config=output_data_config,
    hyperparameters={
        "epochs": 30,
        "batch_size": 8,
        "lr": 1e-4,
        # train_original_rel / train_hazy_rel left at their defaults: "GT" / "hazy"
    },
)

train_input = InputData(
    channel_name="training",
    data_source=f"s3://{BUCKET}/{DATA_PREFIX}",   # contains GT/ and hazy/ subfolders
)

print("\nLaunching training job...")
model_trainer.train(
    input_data_config=[train_input],
    wait=False,
    logs=True,
    on_submit=lambda job: print("SUBMITTED job:", job.training_job_name, flush=True),
)
print("\nDone.")
