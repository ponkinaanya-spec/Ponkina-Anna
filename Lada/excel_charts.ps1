# Собрать редактируемые диаграммы и выгрузить рисунок Excel для статьи.
$ErrorActionPreference = 'Stop'
$directory = $PSScriptRoot
$excel = New-Object -ComObject Excel.Application
$excel.DisplayAlerts = $false
$book = $null

# Общая настройка точечных диаграмм и подписей осей.
function New-Chart($sheet, $title, $x, $y, [int]$top) {
    $item = $sheet.ChartObjects().Add(510, $top, 630, 220)
    $chart = $item.Chart
    $chart.ChartType = -4169
    $chart.HasTitle = $true
    $chart.ChartTitle.Text = $title
    $chart.ChartTitle.Font.Size = 12
    foreach ($n in 1,2) {
        $axis = $chart.Axes($n)
        $axis.HasTitle = $true
        $axis.AxisTitle.Text = @($x,$y)[$n-1]
        $axis.AxisTitle.Font.Size = 10
        $axis.TickLabels.Font.Size = 9
    }
    return $chart
}

# Привязка ряда к исходным ячейкам, чтобы диаграмма редактировалась в Excel.
function Add-Series($chart, $name, $x, $y, [int]$type, [int]$color) {
    $series = $chart.SeriesCollection().NewSeries()
    $series.Name = $name
    $series.XValues = $x
    $series.Values = $y
    $series.ChartType = $type
    if ($type -eq -4169) {
        $series.MarkerStyle = 8
        $series.MarkerSize = 3
        $series.MarkerBackgroundColor = $color
        $series.MarkerForegroundColor = $color
    } else {
        $series.Format.Line.ForeColor.RGB = $color
    }
    return $series
}

try {
    $book = $excel.Workbooks.Open((Join-Path $directory 'Лада_данные_для_графиков.xlsx'),0,$true)
    $meta = Get-Content -LiteralPath (Join-Path $directory 'dataset.json') -Raw | ConvertFrom-Json
    $test = $book.Worksheets.Item('Тест')
    $check = $book.Worksheets.Add()
    $check.Name = 'Excel — проверка НС'
    $last = [int]$meta.counts.test+1
    $check.Range('A1').Value2 = 'Цена, млн руб.'
    $check.Range('B1').Value2 = 'Прогноз, млн руб.'
    $check.Range('D1').Value2 = 'Линия совпадения'
    $check.Range("A2:A$last").FormulaR1C1 = "='Тест'!RC3/1000000"
    $check.Range("B2:B$last").FormulaR1C1 = "='Тест'!RC4/1000000"
    $check.Range('D2').Value2 = 0
    $check.Range('D3').Value2 = 2.4
    $check.Columns.Item('A:D').ColumnWidth = 19
    $check.Range('A1:D1').Font.Bold = $true
    $chart = New-Chart $check "$($meta.counts.test) тестовых объявлений Lada" 'Цена объявления, млн руб.' 'Прогноз, млн руб.' 5
    $null = Add-Series $chart 'Нейросимулятор 5' $check.Range("A2:A$last") $check.Range("B2:B$last") -4169 10118181
    $line = Add-Series $chart 'Точное совпадение' $check.Range('D2:D3') $check.Range('D2:D3') 75 7500402
    $line.Format.Line.DashStyle = 4
    foreach ($n in 1,2) {
        $chart.Axes($n).MinimumScale = 0
        $chart.Axes($n).MaximumScale = 2.4
        $chart.Axes($n).MajorUnit = .6
    }
    $chart.HasLegend = $true
    $chart.Legend.Position = -4107
    $check.Activate()
    if (!$chart.Export((Join-Path $directory 'excel_проверка.png'),'PNG')) { throw 'Не удалось экспортировать диаграмму' }

    # Две пары сценарных диаграмм: по пробегу и по году выпуска.
    $scenario = $book.Worksheets.Item('Сценарии')
    for ($i=0; $i -lt 2; $i++) {
        $start = 2+31*$i
        $end = $start+30
        $chart = New-Chart $scenario $meta.profiles[$i].name 'Пробег, км' 'Прогноз, руб.' (5+230*$i)
        $line = Add-Series $chart 'Нейросимулятор 5' $scenario.Range("B${start}:B$end") $scenario.Range("C${start}:C$end") 75 2710196
        $line.Format.Line.DashStyle = 4
        $null = Add-Series $chart 'Трансформер Python' $scenario.Range("B${start}:B$end") $scenario.Range("D${start}:D$end") 75 10052133
        $chart.HasLegend = $true
        $chart.Legend.Position = -4107
    }
    $years = $book.Worksheets.Item('Год выпуска')
    $start = 2
    for ($i=0; $i -lt $meta.profiles.Count; $i++) {
        $profile = $meta.profiles[$i]
        $end = $start + $profile.years.Count - 1
        $chart = New-Chart $years $profile.name 'Год выпуска' 'Прогноз, руб.' (5+230*$i)
        $null = Add-Series $chart 'Нейросимулятор 5' $years.Range("B${start}:B$end") $years.Range("C${start}:C$end") -4169 2710196
        $null = Add-Series $chart 'Трансформер Python' $years.Range("B${start}:B$end") $years.Range("D${start}:D$end") -4169 10052133
        $chart.HasLegend = $true
        $chart.Legend.Position = -4107
        $chart.Axes(1).MinimumScale = $profile.years[0] - 1
        $chart.Axes(1).MaximumScale = $profile.years[-1] + 1
        $chart.Axes(1).MajorUnit = 2
        $start = $end+1
    }
    $learning = $book.Worksheets.Item('Обучение')
    $chart = New-Chart $learning 'Ошибки персептрона' 'Итерация' 'Ошибка программы' 5
    $null = Add-Series $chart 'Обучение' $learning.Range('A2:A1001') $learning.Range('B2:B1001') 75 10052133
    $null = Add-Series $chart 'Валидация' $learning.Range('A2:A1001') $learning.Range('C2:C1001') 75 2710196
    $chart.HasLegend = $true
    $chart.Legend.Position = -4107
    $summary = $book.Worksheets.Item('Метрики')
    $summary.Columns.Item('A:D').AutoFit() | Out-Null
    $summary.Activate()
    $book.SaveAs((Join-Path $directory 'Лада_результаты.xlsx'),51)
} finally {
    if ($null -ne $book) { $book.Close($false) }
    $excel.Quit()
}
