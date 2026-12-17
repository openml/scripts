#!/bin/bash
set -a && source .env && set +a && rclone copy /openml/tmp-seaweedfs-populate/datasets/0000  openml-seaweedfs:datasets/ --transfers 8 --s3-upload-concurrency=8 --s3-chunk-size=64M --progress
