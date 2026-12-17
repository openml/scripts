from s3_helper import create_s3_client, _make_bucket_public


def main():
    s3_client = create_s3_client()
    for bucket in ("automlbenchmark2023", "benchmark-test", "datasets", "runs"):
        _make_bucket_public(s3_client, bucket)

if __name__ == '__main__':
    main()
