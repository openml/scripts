#!/bin/bash

# Copy all tar files inside a directory to seaweedfs
# Set the .env file with SeaweedFS
# AWS_ACCESS_KEY
# AWS_SECRET_KEY

set -e

set -a
source .env
set +a


for TARFILE in /openml/tmp-seaweedfs-populate/runs/0000/0000/*.tar; do
    [ -e "$TARFILE" ] || continue
# Alternative:
#for i in $(seq -f "%04g"  1059); do
#    TARFILE="/openml/tmp-seaweedfs-populate/runs/0000/0000/${i}.tar"
    echo "=========================================="
    echo "Starting copy of ${TARFILE}"
    echo "=========================================="
    ratarmount -P 0 --index-folders /tmp $TARFILE /tmp/tar_mount
    rclone copy /tmp/tar_mount openml-seaweedfs:runs/0000/0000 --transfers 4 --checkers 16 --s3-upload-concurrency=4 --s3-chunk-size=64M --stats 30s --stats-one-line --stats-log-level NOTICE
    fusermount -u /tmp/tar_mount
    rm $TARFILE
    echo "Finished ${TARFILE}"
done

