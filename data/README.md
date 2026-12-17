# Данные исследования

## Численные траектории

Архив [collection.npz](../results/expressions/collection.npz) содержит
225 численно рассчитанных траекторий. Их можно получить заново командой
`python -m maxwell_distill.experiment --save-collection`.
Префиксы массивов `train`, `calibration`, `validation` и `test` обозначают
разбиения. Суффиксы `initial`, `future`, `material` и `family` обозначают
начальный кадр, десять будущих кадров, карты обратной проницаемости
и проводимости и тип среды. Подробности симуляции приведены в
[ноутбуке](../maxwell_distillation.ipynb).

Архив хранит чистые кадры. В обоих шумовых условиях используется та же
реализация шума на калибровочных кадрах. В условии `noisy_validation`
независимый шум добавляется к будущим кадрам валидации для выбора графов.
Учитель выбирается по чистой валидации, после чего его веса фиксируются.
Тестовые кадры одинаковы во всех условиях. [Конфигурация запуска](../results/expressions/noisy_validation/summary.json).

## Оптические параметры

Файлы каталога `materials/` содержат коэффициенты дисперсии из
refractiveindex.info. Из каждой формулы вычисляется одно значение
показателя преломления при длине волны 0,55 мкм.
[Описание базы и лицензия CC0](https://refractiveindex.info/about).
[Статья о базе данных](https://doi.org/10.1038/s41597-023-02898-2).

| Файл в проекте | Запись базы | Первичная публикация |
| --- | --- | --- |
| [SiO2_Malitson.yml](materials/SiO2_Malitson.yml) | [Кварцевое стекло](https://github.com/polyanskiy/refractiveindex.info-database/blob/main/database/data/main/SiO2/nk/Malitson.yml) | [Malitson, 1965](https://doi.org/10.1364/JOSA.55.001205) |
| [H2O_Daimon-20.0C.yml](materials/H2O_Daimon-20.0C.yml) | [Вода при 20 °C](https://github.com/polyanskiy/refractiveindex.info-database/blob/main/database/data/main/H2O/nk/Daimon-20.0C.yml) | [Daimon и Masumura, 2007](https://doi.org/10.1364/AO.46.003811) |

## Измерения TDR

Три записи лабораторного эксперимента Lawrence Berkeley National Laboratory: короткозамкнутые неповреждённые коаксиальные кабели длиной 5, 10 и 20 м. Первый столбец содержит время в мкс, второй — напряжение в мВ. CSV сохранены без правок, суммарно 116 481 байт.

| Файл | Источник | SHA-256 |
| --- | --- | --- |
| `tdr_5m.csv` | [GDR](https://gdr.openei.org/files/1164/TDR_20180404141951u.csv) | `198407f7fabcdf320b204d1711a2979f5b09aa8ab282c66637acac1f75a32283` |
| `tdr_10m.csv` | [GDR](https://gdr.openei.org/files/1164/TDR_20180404135441u.csv) | `98586b848b6c7da0a4cb542a69fdd7417ae12c3819721ab61e87de6316e06013` |
| `tdr_20m.csv` | [GDR](https://gdr.openei.org/files/1164/TDR_20180404134819u.csv) | `cd8f0336f19d6bf2cd6db6ad32c1cd8f440b4faa6d3103fea8f3c457d73d6897` |

Wu, Y. & Wang, J. (2018). *WISE-CASING: Time Domain Reflectometry Data from Lab Experiment on Coaxial Cable*. [DOI 10.15121/1559012](https://doi.org/10.15121/1559012). [Страница набора и лицензия](https://gdr.openei.org/submissions/1164).

