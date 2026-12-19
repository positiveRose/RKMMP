"""Управление общим журналом DeepSeek без обращения к API."""
import argparse
import json
from pathlib import Path
import sqlite3

from src.rag.external_budget import BudgetError, Ledger, Policy

ESTIMATE_NOTICE = ("Резерв после таймаута — локальная оценка. Фактическое списание "
                   "провайдера неизвестно и может превысить резерв.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=ESTIMATE_NOTICE)
    parser.add_argument("action", choices=("status", "migrate", "accept-estimate", "reconcile", "amend"))
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--new-policy", type=Path)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--usage", nargs=2, type=int, metavar=("INPUT", "OUTPUT"))
    parser.add_argument("--confirm-provider-reconciled", action="store_true")
    parser.add_argument("--confirm-estimated-charge", action="store_true",
                        help="Явно принять резерв указанного таймаута для продолжения работы")
    parser.add_argument("--approve-new-budget", action="store_true")
    args = parser.parse_args()
    if not args.ledger.is_file():
        parser.error("Общий журнал ещё не создан")
    if args.action == "accept-estimate" and (
        not args.confirm_estimated_charge or not args.attempt or args.usage is not None
    ):
        parser.error("Укажите --attempt и --confirm-estimated-charge без --usage. " + ESTIMATE_NOTICE)
    ledger = Ledger(args.ledger, Policy.from_file(args.policy))
    if args.action == "migrate":
        ledger.migrate()
    if args.action == "accept-estimate":
        ledger.accept_estimate(args.attempt, confirmed=args.confirm_estimated_charge)
    if args.action == "amend":
        if not (args.approve_new_budget and args.new_policy):
            parser.error("Укажите подтверждённый новый файл лимитов")
        new_policy = Policy.from_file(args.new_policy)
        ledger.amend(new_policy)
        ledger = Ledger(args.ledger, new_policy)
    if args.action == "reconcile":
        if not args.confirm_provider_reconciled or not args.attempt or args.usage is None:
            parser.error("Завершите все процессы и подтвердите usage найденной попытки в кабинете DeepSeek")
        ledger.reconcile(args.attempt, args.usage)
    print(json.dumps(ledger.status() | {"estimate_notice": ESTIMATE_NOTICE}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (BudgetError, ValueError, OSError, sqlite3.Error) as exc:
        raise SystemExit(str(exc)) from None
