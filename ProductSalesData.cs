using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace ProductSalesAnomalyDetection
{
    public class ProductSalesData
    {
        [LoadColumn(0)]
        public string? Month;

        [LoadColumn(1)]
        public float numSales;
    }

    public class ProductSalesSpikePrediction
    {
        public string? Month;

        public float numSales;

        [VectorType(3)]
        public double[]? Prediction { get; set; }
    }

    public class ProductSalesChangePointPrediction
    {
        public string? Month;

        public float numSales;

        [VectorType(4)]
        public double[]? Prediction { get; set; }
    }
}
