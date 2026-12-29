"""The codes of languages, and the one a language is held by however it is given."""

import re
import unicodedata
from typing import Annotated

from pydantic import AfterValidator

_SHORT = """
aar:aa abk:ab afr:af aka:ak alb:sq amh:am ara:ar arg:an arm:hy asm:as ava:av ave:ae aym:ay aze:az bak:ba bam:bm baq:eu
bel:be ben:bn bis:bi bod:bo bos:bs bre:br bul:bg bur:my cat:ca ces:cs cha:ch che:ce chi:zh chu:cu chv:cv cor:kw cos:co
cre:cr cym:cy cze:cs dan:da deu:de div:dv dut:nl dzo:dz ell:el eng:en epo:eo est:et eus:eu ewe:ee fao:fo fas:fa fij:fj
fin:fi fra:fr fre:fr fry:fy ful:ff geo:ka ger:de gla:gd gle:ga glg:gl glv:gv gre:el grn:gn guj:gu hat:ht hau:ha heb:he
her:hz hin:hi hmo:ho hrv:hr hun:hu hye:hy ibo:ig ice:is ido:io iii:ii iku:iu ile:ie ina:ia ind:id ipk:ik isl:is ita:it
jav:jv jpn:ja kal:kl kan:kn kas:ks kat:ka kau:kr kaz:kk khm:km kik:ki kin:rw kir:ky kom:kv kon:kg kor:ko kua:kj kur:ku
lao:lo lat:la lav:lv lim:li lin:ln lit:lt ltz:lb lub:lu lug:lg mac:mk mah:mh mal:ml mao:mi mar:mr may:ms mkd:mk mlg:mg
mlt:mt mon:mn mri:mi msa:ms mya:my nau:na nav:nv nbl:nr nde:nd ndo:ng nep:ne nld:nl nno:nn nob:nb nor:no nya:ny oci:oc
oji:oj ori:or orm:om oss:os pan:pa per:fa pli:pi pol:pl por:pt pus:ps que:qu roh:rm ron:ro rum:ro run:rn rus:ru sag:sg
san:sa sin:si slk:sk slo:sk slv:sl sme:se smo:sm sna:sn snd:sd som:so sot:st spa:es sqi:sq srd:sc srp:sr ssw:ss sun:su
swa:sw swe:sv tah:ty tam:ta tat:tt tel:te tgk:tg tgl:tl tha:th tib:bo tir:ti ton:to tsn:tn tso:ts tuk:tk tur:tr twi:tw
uig:ug ukr:uk urd:ur uzb:uz ven:ve vie:vi vol:vo wel:cy wln:wa wol:wo xho:xh yid:yi yor:yo zha:za zho:zh zul:zu
"""
"""ISO 639-2 codes, both the terminology and the bibliographic one, each with its ISO 639-1 code."""
SHORT_CODES = dict(pair.split(":") for pair in _SHORT.split())


_NAMES = """
aa afar, ab abkhazian, ae avestan, af afrikaans, ak akan, am amharic, an aragonese, ar arabic, as assamese, av avaric,
ay aymara, az azerbaijani, ba bashkir, be belarusian, bg bulgarian, bi bislama, bm bambara, bn bangla, bn bengali, bo
tibetan, br breton, bs bosnian, ca catalan, ca valencian, ce chechen, ch chamorro, co corsican, cr cree, cs czech, cu
church slavic, cv chuvash, cy welsh, da danish, de german, dv divehi, dz dzongkha, ee ewe, el greek, en english, eo
esperanto, es spanish, es castilian, et estonian, eu basque, fa persian, fa farsi, ff fula, fi finnish, fil filipino,
fj fijian, fo faroese, fr french, fy western frisian, fy frisian, ga irish, gd scottish gaelic, gd gaelic, gl
galician, gn guarani, gu gujarati, gv manx, ha hausa, haw hawaiian, he hebrew, hi hindi, ho hiri motu, hr croatian, ht
haitian creole, ht haitian, hu hungarian, hy armenian, hz herero, ia interlingua, id indonesian, ie interlingue, ig
igbo, ii sichuan yi, ik inupiaq, io ido, is icelandic, it italian, iu inuktitut, ja japanese, jv javanese, ka
georgian, kg kongo, ki kikuyu, kj kuanyama, kk kazakh, kl kalaallisut, km khmer, kn kannada, ko korean, kr kanuri, ks
kashmiri, ku kurdish, kv komi, kw cornish, ky kyrgyz, ky kirghiz, la latin, lb luxembourgish, lb letzeburgesch, lg
ganda, li limburgish, ln lingala, lo lao, lt lithuanian, lu luba-katanga, lv latvian, mg malagasy, mh marshallese, mi
maori, mk macedonian, ml malayalam, mn mongolian, mr marathi, ms malay, mt maltese, my burmese, my myanmar, na nauru,
nb norwegian bokmal, nb bokmal, nd north ndebele, ne nepali, ng ndonga, nl dutch, nl flemish, nn norwegian nynorsk, nn
nynorsk, no norwegian, nr south ndebele, nv navajo, ny nyanja, ny chichewa, oc occitan, oj ojibwa, om oromo, om afaan
oromo, or odia, or oriya, os ossetic, pa punjabi, pa panjabi, pi pali, pl polish, ps pashto, ps pushto, pt portuguese,
qu quechua, rm romansh, rn rundi, ro romanian, ro moldavian, ro moldovan, ru russian, rw kinyarwanda, sa sanskrit, sc
sardinian, sd sindhi, se northern sami, sg sango, si sinhala, si sinhalese, sk slovak, sl slovenian, sm samoan, sn
shona, so somali, sq albanian, sr serbian, ss swati, st southern sotho, su sundanese, sv swedish, sw swahili, ta
tamil, te telugu, tg tajik, th thai, ti tigrinya, tk turkmen, tl tagalog, tn tswana, to tongan, tr turkish, ts tsonga,
tt tatar, tw twi, ty tahitian, ug uyghur, ug uighur, uk ukrainian, ur urdu, uz uzbek, ve venda, vi vietnamese, vo
volapuk, wa walloon, wo wolof, xh xhosa, yi yiddish, yo yoruba, yue cantonese, za zhuang, zh chinese, zh mandarin, zu
zulu
"""
"""Each ISO 639 code with an English name of its language, in lower case and without accents."""
CODES = {name: code for code, name in (" ".join(entry.split()).split(" ", 1) for entry in _NAMES.split(","))}
"""The code of a language by its English name."""
_OTHER = {"iw": "he", "in": "id", "ji": "yi", "jw": "jv", "cmn": "zh", "zh-yue": "yue"}
"""Codes in use for a language that is held by another one."""
LANGUAGE_FORMS = "a code such as `en`, or its English name; of `en-US` only `en` counts"
"""How a language is given to a setting: what `language_code` takes."""


def language_code(given: str) -> str:
    """Return the ISO 639 code of the language `given` as a code, with or without a region, or by its English name.

    It has two letters where the language has such a code, and three otherwise. Upper and lower case are the same.

    Raises:
        ValueError: `given` is neither.
    """
    folded = unicodedata.normalize("NFKD", given.strip().casefold())
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    if plain in CODES:
        return CODES[plain]
    base, *more = re.split("[-_]", plain)
    if more and (language := _OTHER.get(f"{base}-{more[0]}")):
        return language
    code = CODES.get(base, base)
    if not re.fullmatch("[a-z]{2,3}", code):
        raise ValueError(f"{given!r} is no language senselab knows; give its ISO 639 code, such as 'en'")
    return SHORT_CODES.get(code) or _OTHER.get(code, code)


UNDETERMINED = "und"
"""The ISO 639 code of a transcript in more than one language, or in one that could not be told."""
LanguageCode = Annotated[str, AfterValidator(language_code)]
"""The ISO 639 code of a language, held as `language_code` gives it."""
