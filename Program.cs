using Microsoft.ML;
using ProductSalesAnomalyDetection;

string _dataPath = GetDataPath();
const int _docsize = 36;

Console.WriteLine("====================================================");
Console.WriteLine(" ML.NET - Deteção de Anomalias em Vendas de Produto");
Console.WriteLine("====================================================");
Console.WriteLine();

Console.WriteLine("Ficheiro de dados utilizado:");
Console.WriteLine(_dataPath);
Console.WriteLine();

if (!File.Exists(_dataPath))
{
    Console.WriteLine("Erro: o ficheiro product-sales.csv não foi encontrado.");
    Console.WriteLine("Confirma se o ficheiro está dentro da pasta Data do projeto.");
    return;
}

MLContext mlContext = new MLContext();

IDataView dataView = mlContext.Data.LoadFromTextFile<ProductSalesData>(
    path: _dataPath,
    hasHeader: true,
    separatorChar: ',');

DetectSpike(mlContext, _docsize, dataView);
DetectChangepoint(mlContext, _docsize, dataView);

Console.WriteLine("Processo concluído com sucesso.");
Console.WriteLine();

string GetDataPath()
{
    string outputDataPath = Path.Combine(
        AppContext.BaseDirectory,
        "Data",
        "product-sales.csv");

    string projectDataPath = Path.GetFullPath(
        Path.Combine(
            AppContext.BaseDirectory,
            @"..\..\..\Data\product-sales.csv"));

    if (File.Exists(outputDataPath))
    {
        return outputDataPath;
    }

    return projectDataPath;
}

IDataView CreateEmptyDataView(MLContext mlContext)
{
    IEnumerable<ProductSalesData> enumerableData = new List<ProductSalesData>();

    return mlContext.Data.LoadFromEnumerable(enumerableData);
}

void DetectSpike(MLContext mlContext, int docSize, IDataView productSales)
{
    Console.WriteLine("====================================================");
    Console.WriteLine(" 1. Deteção de Spikes");
    Console.WriteLine("====================================================");
    Console.WriteLine("Objetivo: identificar picos temporários nas vendas.");
    Console.WriteLine();

    var iidSpikeEstimator = mlContext.Transforms.DetectIidSpike(
        outputColumnName: nameof(ProductSalesSpikePrediction.Prediction),
        inputColumnName: nameof(ProductSalesData.numSales),
        confidence: 95d,
        pvalueHistoryLength: docSize / 4);

    ITransformer iidSpikeTransform = iidSpikeEstimator.Fit(
        CreateEmptyDataView(mlContext));

    IDataView transformedData = iidSpikeTransform.Transform(productSales);

    var predictions = mlContext.Data.CreateEnumerable<ProductSalesSpikePrediction>(
        transformedData,
        reuseRowObject: false);

    int totalRecords = 0;
    int totalSpikes = 0;

    Console.WriteLine("Mês\tVendas\t\tAlerta\tP-Value\tObservação");
    Console.WriteLine("----------------------------------------------------");

    foreach (var p in predictions)
    {
        if (p.Prediction is null)
        {
            continue;
        }

        totalRecords++;

        int alert = Convert.ToInt32(p.Prediction[0]);
        double pValue = p.Prediction[2];

        bool isSpike = alert == 1;

        if (isSpike)
        {
            totalSpikes++;
        }

        string observation = isSpike
            ? "Spike detetado - pico temporário nas vendas"
            : "Valor normal";

        Console.WriteLine(
            $"{p.Month}\t{p.numSales:F2}\t\t{alert}\t{pValue:F2}\t{observation}");
    }

    Console.WriteLine();
    Console.WriteLine("Resumo da deteção de spikes:");
    Console.WriteLine($"Total de registos analisados: {totalRecords}");
    Console.WriteLine($"Total de spikes detetados: {totalSpikes}");
    Console.WriteLine();
}

void DetectChangepoint(MLContext mlContext, int docSize, IDataView productSales)
{
    Console.WriteLine("====================================================");
    Console.WriteLine(" 2. Deteção de Change Points");
    Console.WriteLine("====================================================");
    Console.WriteLine("Objetivo: identificar mudanças persistentes no padrão das vendas.");
    Console.WriteLine();

    var iidChangePointEstimator = mlContext.Transforms.DetectIidChangePoint(
        outputColumnName: nameof(ProductSalesChangePointPrediction.Prediction),
        inputColumnName: nameof(ProductSalesData.numSales),
        confidence: 95d,
        changeHistoryLength: docSize / 4);

    ITransformer iidChangePointTransform = iidChangePointEstimator.Fit(
        CreateEmptyDataView(mlContext));

    IDataView transformedData = iidChangePointTransform.Transform(productSales);

    var predictions = mlContext.Data.CreateEnumerable<ProductSalesChangePointPrediction>(
        transformedData,
        reuseRowObject: false);

    int totalRecords = 0;
    int totalChangePoints = 0;

    Console.WriteLine("Mês\tVendas\t\tAlerta\tP-Value\tMartingale\tObservação");
    Console.WriteLine("--------------------------------------------------------------------");

    foreach (var p in predictions)
    {
        if (p.Prediction is null)
        {
            continue;
        }

        totalRecords++;

        int alert = Convert.ToInt32(p.Prediction[0]);
        double pValue = p.Prediction[2];
        double martingaleValue = p.Prediction[3];

        bool isChangePoint = alert == 1;

        if (isChangePoint)
        {
            totalChangePoints++;
        }

        string observation = isChangePoint
            ? "Change point detetado - possível mudança persistente no padrão"
            : "Sem mudança persistente detetada";

        Console.WriteLine(
            $"{p.Month}\t{p.numSales:F2}\t\t{alert}\t{pValue:F2}\t{martingaleValue:F2}\t\t{observation}");
    }

    Console.WriteLine();
    Console.WriteLine("Resumo da deteção de change points:");
    Console.WriteLine($"Total de registos analisados: {totalRecords}");
    Console.WriteLine($"Total de change points detetados: {totalChangePoints}");
    Console.WriteLine();
}