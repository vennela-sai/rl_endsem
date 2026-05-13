from k_llm_toc.domains.mpe_simple_adversary import make_simple_adversary_env
from k_llm_toc.domains.registry import DomainSpec, register_domain

# Default registration
register_domain(
    DomainSpec(
        domain_id="posg_simple_adversary",
        version="1",
        display_name="MPE simple_adversary_v3 (Parallel)",
        make_env=make_simple_adversary_env,
    )
)

