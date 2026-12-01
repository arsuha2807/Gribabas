import json
import requests
import wikipediaapi

from bs4 import BeautifulSoup

MUSHROOMS = [
    "Amanita citrina",
    "Amanita muscaria",
    "Amanita pantherina",
    "Amanita rubescens",
    "Apioperdon pyriforme",
    "Armillaria borealis",
    "Artomyces pyxidatus",
    "Bjerkandera adusta",
    "Boletus edulis",
    "Boletus reticulatus",
    "Calocera viscosa",
    "Calycina citrina",
    "Cantharellus cibarius",
    "Cerioporus squamosus",
    "Cetraria islandica",
    "Chlorociboria aeruginascens",
    "Chondrostereum purpureum",
    "Cladonia fimbriata",
    "Cladonia rangiferina",
    "Cladonia stellaris",
    "Clitocybe nebularis",
    "Coltricia perennis",
    "Coprinellus disseminatus",
    "Coprinellus micaceus",
    "Coprinopsis atramentaria",
    "Coprinus comatus",
    "Crucibulum laeve",
    "Daedaleopsis confragosa",
    "Daedaleopsis tricolor",
    "Evernia mesomorpha",
    "Evernia prunastri",
    "Flammulina velutipes",
    "Fomes fomentarius",
    "Fomitopsis betulina",
    "Fomitopsis pinicola",
    "Ganoderma applanatum",
    "Graphis scripta",
    "Gyromitra esculenta",
    "Gyromitra gigas",
    "Gyromitra infula",
    "Hericium coralloides",
    "Hygrophoropsis aurantiaca",
    "Hypholoma fasciculare",
    "Hypholoma lateritium",
    "Hypogymnia physodes",
    "Imleria badia",
    "Inonotus obliquus",
    "Kuehneromyces mutabilis",
    "Lactarius deliciosus",
    "Lactarius torminosus",
    "Lactarius turpis",
    "Laetiporus sulphureus",
    "Leccinum albostipitatum",
    "Leccinum aurantiacum",
    "Leccinum scabrum",
    "Leccinum versipelle",
    "Lepista nuda",
    "Lobaria pulmonaria",
    "Lycoperdon perlatum",
    "Macrolepiota procera",
    "Merulius tremellosus",
    "Mutinus ravenelii",
    "Nectria cinnabarina",
    "Panellus stipticus",
    "Parmelia sulcata",
    "Paxillus involutus",
    "Peltigera aphthosa",
    "Peltigera praetextata",
    "Phaeophyscia orbicularis",
    "Phallus impudicus",
    "Phellinus igniarius",
    "Phellinus tremulae",
    "Phlebia radiata",
    "Pholiota aurivella",
    "Pholiota squarrosa",
    "Physcia adscendens",
    "Platismatia glauca",
    "Pleurotus ostreatus",
    "Pleurotus pulmonarius",
    "Pseudevernia furfuracea",
    "Rhytisma acerinum",
    "Sarcomyxa serotina",
    "Sarcoscypha austriaca",
    "Sarcosoma globosum",
    "Schizophyllum commune",
    "Stereum hirsutum",
    "Stropharia aeruginosa",
    "Suillus granulatus",
    "Suillus grevillei",
    "Suillus luteus",
    "Trametes hirsuta",
    "Trametes ochracea",
    "Trametes versicolor",
    "Tremella mesenterica",
    "Trichaptum biforme",
    "Tricholomopsis rutilans",
    "Urnula craterium",
    "Verpa bohemica",
    "Vulpicida pinastri",
    "Xanthoria parietina"
]

wiki_ru = wikipediaapi.Wikipedia(
    language='ru',
    user_agent='gribabas'
)

wiki_en = wikipediaapi.Wikipedia(
    language='en',
    user_agent='gribabas'
)

result = []

PLACEHOLDER = (
    "https://upload.wikimedia.org/wikipedia/commons/"
    "6/65/No-Image-Placeholder.svg"
)

def get_image(title):

    try:

        url = (
            "https://en.wikipedia.org/w/api.php"
            "?action=query"
            "&prop=pageimages"
            "&format=json"
            "&piprop=original"
            f"&titles={title}"
        )

        data = requests.get(url).json()

        pages = data["query"]["pages"]

        for page in pages.values():

            if "original" in page:
                return page["original"]["source"]

    except:
        pass

    return PLACEHOLDER

for mushroom in MUSHROOMS:

    print(f'Парсим: {mushroom}')

    try:

        page_ru = wiki_ru.page(mushroom)

        if page_ru.exists():

            page = page_ru
            wiki_lang = 'ru'

        else:

            page = wiki_en.page(mushroom)
            wiki_lang = 'en'

        if not page.exists():

            print('Нет страницы')
            continue

        summary = page.summary[:1200]

        image = get_image(mushroom)

        wiki_url = (
            f'https://{wiki_lang}.wikipedia.org/wiki/'
            f'{mushroom.replace(" ", "_")}'
        )

        russian_name = mushroom

        edible = 'Неизвестно'

        habitat = 'Не указано'

        response = requests.get(wiki_url)

        soup = BeautifulSoup(
            response.text,
            'html.parser'
        )

        heading = soup.select_one('#firstHeading')

        if heading:
            russian_name = heading.text.strip()

        rows = soup.select('.infobox tr')

        for row in rows:

            text = row.get_text(
                ' ',
                strip=True
            ).lower()

            if (
                'ядовит' in text or
                'poison' in text
            ):
                edible = 'Ядовитый'

            if (
                'съедоб' in text or
                'edible' in text
            ):
                edible = 'Съедобный'

            if (
                'местообит' in text or
                'habitat' in text
            ):
                habitat = row.get_text(
                    ' ',
                    strip=True
                )

        result.append({

            'russian_name': russian_name,

            'latin_name': mushroom,

            'summary': summary,

            'image': image,

            'edible': edible,

            'habitat': habitat,

            'wiki': wiki_url

        })

        print('OK')

    except Exception as e:

        print('ОШИБКА:', mushroom)
        print(e)

with open(
    '../public/mushrooms.json',
    'w',
    encoding='utf-8'
) as f:

    json.dump(
        result,
        f,
        ensure_ascii=False,
        indent=2
    )

print(f'\nГОТОВО: {len(result)} грибов')