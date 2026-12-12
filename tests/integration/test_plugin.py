from claimsqa.records.store import RecordStore

from conftest import CONFIGS

PLUGIN = '''
from claimsqa.methods.base import Method, MethodSettings, register_method
from claimsqa.records.schemas import MethodOutput


@register_method("my_method")
class MyMethod(Method):
    class Settings(MethodSettings):
        n: int = 2

    def build_context(self, unit):
        hits = unit.retrieval.hits[:self.settings.n]
        ctx = "\\n".join(h.text for h in hits)
        return MethodOutput(method=self.name, context=ctx,
                            context_tokens=self.tools.tokenizer.count(ctx))
'''


def test_plugin_arm(cli, tmp_path, capsys):
    f = tmp_path / "my_plugin.py"
    f.write_text(PLUGIN)
    code = cli("--plugins", str(f), "run", "--config", str(CONFIGS / "smoke_fake.yaml"),
               "--run-id", "pl", "--set",
               "arms=[{name: B0, method: no_retrieval}, {name: M, method: my_method}]")
    assert code == 0
    recs = list(RecordStore(cli.out / "pl").iter_records())
    assert {r.arm for r in recs} == {"B0", "M"} and all(r.status == "done" for r in recs)
    assert all(r.method_output_ref for r in recs if r.arm == "M")
    assert cli("--plugins", str(f), "list-methods") == 0
    assert "my_method" in capsys.readouterr().out


def test_misspelled_method_exit_2(cli, capsys):
    assert cli("run", "--config", str(CONFIGS / "smoke_fake.yaml"), "--run-id", "bad",
               "--set", "arms=[{name: M, method: flat_ragg}]") == 2
