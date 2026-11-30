# Očekávání před hlavním během

Zapsáno 8. 11. 2026, **před** vytvořením tagu `queries-frozen` a před prvním během na testovacích dotazech. Po tagu se soubor nemění (je mezi zmrazenými soubory v `src/evaluation/run.py`). Každé očekávání se po běhu vyhodnotí jako *potvrzeno*, *vyvráceno* nebo *nerozhodnuto* podle pravidla uvedeného u něj; nesplněné očekávání se v Diskusi rozebere stejně jako splněné.

Společné předpoklady: metrika P@10, relevantní = Exact podle WANDS (hlavní pohled, D-016); „vektory“ = předběžná filtrace (přístup 2), u sémantických dotazů je s dodatečnou filtrací totožná; rozhodnutí o testovaných párech podle D-026 v2 (Holm, štítky „naznačuje rozdíl“ / „srovnatelné“ / „data nerozhodují“). Zdroje označené „k ověření“ Filip ještě nečetl; před citací v práci je přečte.

## E1 Dotazy se značkou nebo názvem produktu (21 dotazů, `named_entity = yes`; všechny jsou sémantické, hodnotí se v podmínce bez predikátu)

Očekávám, že **klíčová slova budou mít vyšší průměrné P@10 než vektory**, protože vzácný název (značka, kolekce, model) se v názvu produktu najde doslova a už samotná shoda ukazuje na málo kandidátů, kdežto malý model MiniLM takové názvy spíš podceňuje (Necula & Sireteanu, s. 14 – k ověření). Opora z vývojových dotazů: jediný dotaz „iittala bowl“ (P@10 1,0 proti 0,3), tedy jen ilustrace.

- Jistota: vysoká.
- Jen popisně (21 dotazů je na test málo, D-024). *Potvrzeno*, je-li průměrný rozdíl P@10 klíčová slova − vektory kladný a jeho interval neleží celý pod nulou; *vyvráceno*, je-li rozdíl záporný a interval neleží celý nad nulou; jinak *nerozhodnuto*.

## E2 Sémantické dotazy: vektory proti klíčovým slovům (226 dotazů)

Očekávám, že **vektory budou mít vyšší P@10 než klíčová slova**, protože základní přístup hledá dotaz jako „kterékoli slovo“ (OR) a `ts_rank` nezná vzácnost slov: běžná slova jako „table“ nebo „chair“ mají tisíce shod a nahoru se dostanou produkty s mnoha opakováními, ne ty, které odpovídají významu. Necula & Sireteanu (Tabulka 4 – k ověření) našli na WANDS vektory přibližně na úrovni BM25; náš základní přístup je ale slabší než BM25 (bez IDF, D-019), proto čekám výhru vektorů.

- Jistota: **nízká**. Na jediném popisném vývojovém dotazu („whimsical solar lights“) vyšlo opačně (klíčová slova P@10 1,0, vektory 0,3; viz oddíl o vývojových dotazech níže). Očekávání ponechávám podle mechanismu, protože jeden dotaz na úsudek nestačí; když se nepotvrdí, rozebere se v Diskusi proč.
- Test, pár klíčová slova – předběžná filtrace. *Potvrzeno* při štítku „naznačuje rozdíl“ ve prospěch vektorů; *vyvráceno* při „naznačuje rozdíl“ ve prospěch klíčových slov; *nerozhodnuto* při „srovnatelné“ nebo „data nerozhodují“.

## E3 RRF proti svým vstupům

**E3a – sémantické dotazy:** očekávám, že **RRF bude aspoň tak dobré jako lepší z obou vstupů**, protože oba seznamy se zčásti doplňují a RRF odmění produkty, které jsou vysoko v obou; Necula & Sireteanu (Tabulka 4 – k ověření) uvádějí hybrid jako výrazně lepší než BM25, kdežto samotné vektory ne.

- Jistota: nízká. Na „whimsical solar lights“ bylo RRF (0,7) pod klíčovými slovy (1,0).
- Testy RRF – klíčová slova a RRF – předběžná filtrace. *Potvrzeno*, když RRF neprohraje žádný pár se štítkem „naznačuje rozdíl“; *vyvráceno*, když prohraje aspoň jeden.

**E3b – dotazy se značkou:** očekávám, že **RRF skončí mezi oběma vstupy (nad vektory, pod klíčovými slovy)**, protože slabý vektorový seznam u vzácných názvů přidá do fúze šum.

- Jistota: střední.
- Jen popisně na týchž 21 dotazech: *potvrzeno*, platí-li pro průměrná P@10 pořadí vektory < RRF < klíčová slova; jinak *vyvráceno*.

## E4 Strukturované dotazy (47 dotazů)

Očekávám, že **rozdíly mezi přístupy budou malé**, s mírnou výhodou klíčových slov, protože všechny přístupy mají stejný filtr na třídu produktu (D-021) a zbylá slova dotazu jsou vlastnosti (barva, materiál), které často stojí přímo v názvu nebo popisu; Necula & Sireteanu (Tabulka 5 – k ověření) mají u dotazů s atributy vektory mírně pod BM25.

- Jistota: nízká. Na jediném strukturovaném vývojovém dotazu („shoe closet“) byl rozdíl 0,2 ve prospěch klíčových slov.
- Jen popisně s intervaly (D-026 v2). *Potvrzeno*, když žádný interval rozdílu P@10 neleží celý mimo ±0,10; *vyvráceno*, když aspoň jeden ano. Mírná výhoda klíčových slov se jen popíše.

## E5 Smíšené dotazy proti stejným dotazům bez podmínky (131 dotazů)

Očekávám, že **obchodní podmínka (D-022) nezmění pořadí přístupů**, jen zmenší rozdíly mezi nimi, protože se uplatní na oba seznamy stejně (D-023) a projde jí méně relevantních produktů, takže P@10 klesne všem a přibude remíz.

- Jistota: střední.
- Srovnání se sémantickou podmínkou **na týchž 131 dotazech**. *Potvrzeno*, když se u žádného páru směr průměrného rozdílu P@10 neobrátí a průměrné |ΔP@10| je u smíšených menší; *vyvráceno*, když se směr některého páru se štítkem „naznačuje rozdíl“ obrátí.

## Co ukázaly vývojové dotazy (zjištěno 8. 11. 2026, před tagem)

Tři vývojové dotazy (D-018, z evaluace vyloučené), běhy `results/dev-20261108T011512Z` a `results/dev-20261108T141105Z` (shodné výsledky), P@10 s hodnocením WANDS (Exact):

| Dotaz | Typ | Klíčová slova | Vektory | RRF |
|---|---|---|---|---|
| iittala bowl | značka (sémantický) | 1,0 | 0,3 | 1,0 |
| whimsical solar lights | popisný (sémantický) | 1,0 | 0,3 | 0,7 |
| shoe closet | strukturovaný | 0,6 | 0,4 | 0,5 |

Podporují E1, jdou proti E2, E3a a E4. Očekávání byla navržena z mechanismu přístupů a z literatury; při návrhu byl zohledněn jen první dotaz, zbylé dva byly zkontrolovány dodatečně, ještě před tagem. Očekávání se kvůli třem dotazům neobracejí (ladění podle šumu), u E2, E3a a E4 se snižuje jistota.

## Co sem nepatří

Že dodatečná filtrace (přístup 3) nikdy nedopadne lépe než předběžná (přístup 2), není očekávání: plyne to z konstrukce (seznam přístupu 3 je začátkem seznamu přístupu 2) a v Metodice se uvede jako vlastnost návrhu (D-026 v2, `shortfall.csv`).

---

*Vznik: očekávání a jejich důvody navrhl na Filipovu žádost Claude (Claude Code, Claude Opus 5.5); Filip s nimi 8. 11. 2026 souhlasil a požádal o jejich zápis; po kontrole vývojových dotazů rozhodl očekávání ponechat a doplnit poznámku a nižší jistotu. Záznam v `docs/ai-log.md`.*
