import pyTMD

# set tide model and s3 bucket
s3_bucket = "pytmd-scratch"
tide_model = "CATS2008"
# setup tide model to read from s3
m = pyTMD.io.model(f"s3://{s3_bucket}").from_database(tide_model)
# read tide model datatree with elevations and transports
dtree = m.open_datatree(
    group=("z", "U", "V"), chunks="auto", storage_options={"anon": True}
)
