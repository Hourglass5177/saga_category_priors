"""Privileged ownership inspection for the unchanged original Linux cleanup.

Only this short helper runs through sudo; models and the supervisor remain the
project user. No environment contents or credentials are printed or persisted.
"""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child-json')
    parser.add_argument('--token')
    parser.add_argument('--grace', type=float, default=1.)
    parser.add_argument('--reconcile-reason')
    args = parser.parse_args()
    if args.reconcile_reason:
        from .supervised import CategoryLedger, HOST_LEDGER, VERSION, PREFIX
        from category_priors.object_verification.supervisor import reconcile_abandoned_lease
        ledger = CategoryLedger(HOST_LEDGER, VERSION)
        active = ledger.status()['active']
        if len(active) != 1 or not active[0]['task_id'].startswith(PREFIX):
            raise RuntimeError('Expected exactly one active category-relation lease')
        result = reconcile_abandoned_lease(ledger, args.reconcile_reason)
        result.pop('ledger', None)
    else:
        from category_priors.object_verification.supervisor import _stop_linux
        if not args.child_json or not args.token:
            parser.error('Recorded child identity and token are required')
        result = _stop_linux(json.loads(args.child_json), args.token, args.grace)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
