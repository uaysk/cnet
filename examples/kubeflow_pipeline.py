"""Compile the review-only synthetic refit pipeline locally."""

from argparse import ArgumentParser
from pathlib import Path

from kfp import compiler, dsl


def prepare_pipeline(image):
    @dsl.container_component
    def prepare(dataset: dsl.Output[dsl.Dataset]):
        return dsl.ContainerSpec(
            image=image,
            command=['python', '-m', 'cnet', 'synthetic'],
            args=[dsl.ConcatPlaceholder([dataset.path, '/panel'])],
        )

    @dsl.container_component
    def train(dataset: dsl.Input[dsl.Dataset], result: dsl.Output[dsl.Artifact]):
        return dsl.ContainerSpec(
            image=image,
            command=['python', '-m', 'cnet', 'smoke'],
            args=[dsl.ConcatPlaceholder([result.path, '/run']), '--dataset',
                  dsl.ConcatPlaceholder([dataset.path, '/panel']), '--epochs', '2'],
        )

    @dsl.container_component
    def review(result: dsl.Input[dsl.Artifact]):
        return dsl.ContainerSpec(
            image=image,
            command=['python', '-m', 'cnet', 'review'],
            args=[dsl.ConcatPlaceholder([result.path, '/run/evaluation.json'])],
        )

    @dsl.pipeline(name='cnet-synthetic-refit')
    def pipeline():
        data = prepare()
        trained = train(dataset=data.outputs['dataset'])
        review(result=trained.outputs['result']).set_caching_options(False)

    return pipeline


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--image', default='example.invalid/cnet-fixture:0.1.0')
    args = cli.parse_args()
    compiler.Compiler().compile(prepare_pipeline(args.image), str(args.output))


if __name__ == '__main__':
    main()
