# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/lightkurve/lkdata/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                             |    Stmts |     Miss |   Cover |   Missing |
|--------------------------------- | -------: | -------: | ------: | --------: |
| src/lkdata/\_\_init\_\_.py       |       12 |        0 |    100% |           |
| src/lkdata/\_version.py          |        9 |        0 |    100% |           |
| src/lkdata/datacube.py           |      363 |       24 |     93% |197, 207, 211, 237, 244-246, 356, 379, 383-389, 406, 411, 429, 474, 546, 551, 705, 759-760 |
| src/lkdata/dataseries.py         |      128 |        5 |     96% |47, 120, 230, 261, 264 |
| src/lkdata/dataset.py            |      509 |       38 |     93% |78, 83, 88, 128, 137-163, 178-179, 246-247, 306, 335, 337, 584, 637, 724, 726, 826, 860, 892, 902, 912, 943, 947, 956-959 |
| src/lkdata/mixins.py             |      693 |       65 |     91% |300, 351-357, 493, 520-528, 620, 625, 628-635, 651, 654-661, 838, 984-985, 996, 998-1001, 1075, 1106-1111, 1193, 1331, 1516-1517, 1534-1543, 1582, 1847, 1863-1865, 1880-1883, 1903, 1935, 1951-1995, 2024, 2113 |
| src/lkdata/seriescollection.py   |      137 |        9 |     93% |117, 226, 292, 326, 329-334 |
| src/lkdata/utils/\_\_init\_\_.py |        1 |        0 |    100% |           |
| src/lkdata/utils/bitset.py       |      141 |        3 |     98% |148, 155, 162 |
| src/lkdata/utils/exceptions.py   |        7 |        0 |    100% |           |
| src/lkdata/utils/uncertainty.py  |       97 |        2 |     98% |  561, 592 |
| **TOTAL**                        | **2097** |  **146** | **93%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/lightkurve/lkdata/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/lightkurve/lkdata/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/lightkurve/lkdata/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/lightkurve/lkdata/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Flightkurve%2Flkdata%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/lightkurve/lkdata/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.