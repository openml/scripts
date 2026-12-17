#!/bin/bash

# This script was used for MinIO backup. Because the file listing was very slow on MinIO (because of the millions of files on hdd),
# we used file-list from our database. This might not be necessary for SeaweedFS
# Make sure the --files-from-raw points to a directory containing a file for each folder in the runs/0000/0000 bucket:
# - file 0000 containing
# 0000/0000/0000/0001/weka_generated_run5258986433356798974.xml
# 0000/0000/0000/0001/weka_generated_predictions5823074444642592781.arff
# 0000/0000/0000/0002/weka_generated_run6122377058560190342.xml
# 0000/0000/0000/0002/weka_generated_predictions3181957963973800253.arff
# 0000/0000/0000/0003/weka_generated_run9132413439789109776.xml
# 0000/0000/0000/0003/weka_generated_predictions3473769486886631686.arff
# - file 0001 containing
# 0000/0000/0001/0000/weka_generated_run888623912788811126.xml
# 0000/0000/0001/0000/weka_generated_predictions607166159767711806.arff
# etc.
#
# Create a .env file containing the S3
# AWS_ACCESS_KEY
# AWS_SECRET_KEY
#
# Make sure to tar each folder separately. It might be efficient to do this before writing to disk - I inefficiently just ran a tar command after the download.


set -a
source .env
set +a

for i in $(seq -f "%04g" 119 200); do
    FOLDER="0000/0000/${i}"
    echo "=========================================="
    echo "Starting copy for folder: ${FOLDER}"
    echo "=========================================="

    rclone copy \
         openml-minio:runs \
         /openml/tmp-minio-backup/2026/11/runs/ \
         --stats 30s  --stats-one-line  --stats-log-level NOTICE\
         --transfers=64 --checkers=16 \
         --ignore-size --s3-no-head --s3-no-head-object --no-update-modtime --s3-disable-checksum --use-server-modtime --no-check-dest \
         --max-backlog 100000 --buffer-size 8M \
         --files-from-raw /openml/tmp-minio-backup/run-file-list/output/$i \
         --no-traverse

    echo "Finished folder: ${FOLDER}"
done

echo "All transfers completed!"
