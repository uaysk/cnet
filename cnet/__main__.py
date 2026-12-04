"""Public local CNET commands."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    synthetic = commands.add_parser('synthetic', help='generate a deterministic panel')
    synthetic.add_argument('output', type=Path)
    synthetic.add_argument('--minutes', type=int, default=288)
    synthetic.add_argument('--seed', type=int, default=19)
    run = commands.add_parser('smoke', help='train, calibrate, and score')
    run.add_argument('output', type=Path)
    run.add_argument('--dataset', type=Path)
    run.add_argument('--epochs', type=int, default=2)
    run.add_argument('--seed', type=int, default=19)
    run.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    review = commands.add_parser('review', help='inspect training evidence without any deployment')
    review.add_argument('evaluation', type=Path)
    serve = commands.add_parser('serve', help='serve a bounded example forecast artifact')
    serve.add_argument('artifact', type=Path)
    serve.add_argument('--bind', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8080)
    args = cli.parse_args()
    if args.command == 'synthetic':
        from .synthetic import generate
        generate(args.output, args.minutes, args.seed)
    elif args.command == 'smoke':
        from .workflow import run as train
        stats = train(args.output, dataset=args.dataset, epochs=args.epochs, seed=args.seed, device=args.device)
        print(f"Scored {len(stats['metrics'])} targets across {sum(row['support'] for row in stats['metrics'])} cells.")
    elif args.command == 'review':
        import json
        with args.evaluation.open('rb') as stream:
            evidence = json.load(stream)
        if evidence['serving_action'] != 'retain' or evidence['deployment_enabled'] is not False:
            raise ValueError('expected a review-only training report')
        print(json.dumps(dict(serving_action='retain', support=sum(row['support'] for row in evidence['metrics']))))
    else:
        from .service import serve as app
        app(args.artifact, args.bind, args.port)


if __name__ == '__main__':
    main()
