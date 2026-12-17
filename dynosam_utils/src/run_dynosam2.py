from dynosam_utils.evaluation.runner import run

output_path = "/root/results/Dynosam2/"
# Evaluation after each run (run_analysis), written to output_path/name:
#   "html": metrics.json + interactive report.html
#   "pdf":  the original PDF plots/tables (needs LaTeX for the tables)
ANALYSIS_FORMAT = "html"

kitti_dataset = 0
virtual_kitti_dataset = 1
cluster_dataset = 2
omd_dataset = 3
aria=4
tartan_air = 5
viode = 6
dynoepts=7

def run_sequnce(path, name, data_loader_num, *args, **kwargs):
    parsed_args = {
        "dataset_path": path,
        "output_path": output_path,
        "name": name,
        "run_pipeline": kwargs.get("run_pipeline", True),
        "run_analysis": kwargs.get("run_analysis", True),
        "analysis_format": kwargs.get("analysis_format", ANALYSIS_FORMAT),
    }

    additional_args = [
        "--data_provider_type={}".format(data_loader_num),
        "--v=30",
        "--log_trajectories=true"
    ]


    parsed_args["launch_file"] = "dynosam2_launch.py"
    parsed_args["package"] = "dynosam2_ros"

    if len(args) > 0:
        additional_args.extend(list(args))

    # print(additional_args)
    run(parsed_args, additional_args)

def run_omd():
    run_sequnce("/root/data/vdo_slam/omd/omd/swinging_4_unconstrained_stereo/","test_omd", omd_dataset)

def run_kitti():
    run_sequnce("/root/data/vdo_slam/kitti/kitti/0000/", "test_kitti", kitti_dataset)

def run_viodes():
    # run_sequnce("/root/data/VIODE/parking_lot/high", "parking_lot_night_high", viode)
    run_sequnce("/root/data/VIODE/city_day/high","test_viode", viode)

if __name__ == '__main__':
    # run_omd()
    run_viodes()
