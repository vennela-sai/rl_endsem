from __future__ import annotations

from k_llm_toc.domains import registry  # noqa: F401
from k_llm_toc.domains.registry import list_domains


def main() -> None:
    for d in list_domains():
        print(f"{d.domain_id}:{d.version} - {d.display_name}")


if __name__ == "__main__":
    main()

