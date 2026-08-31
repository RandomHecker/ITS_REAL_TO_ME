#!/usr/bin/env python3

import argparse
from vla_dashboard_ui import build_demo_vla_payload, launch_vla_dashboard_gui, save_vla_dashboard_preview


def main() -> None:
    parser = argparse.ArgumentParser(description='Standalone tool retrieval dashboard demo.')
    parser.add_argument(
        '--question',
        default='User need screwdriver. How can I get the screwdriver.',
        help='User request shown in the dashboard.',
    )
    parser.add_argument(
        '--save-preview',
        default='',
        help='Optional PNG output path. If set, render once and save the preview image instead of opening the live UI.',
    )
    args = parser.parse_args()

    payload = build_demo_vla_payload(args.question)
    if args.save_preview:
        output = save_vla_dashboard_preview(
            image_path=payload['image_path'],
            user_prompt=payload['user_prompt'],
            final_answer=payload['final_answer'],
            output_path=args.save_preview,
            meta=payload['meta'],
        )
        print(output)
        return

    launch_vla_dashboard_gui(
        image_path=payload['image_path'],
        user_prompt=payload['user_prompt'],
        final_answer=payload['final_answer'],
        feedback_out='',
        meta=payload['meta'],
    )


if __name__ == '__main__':
    main()
