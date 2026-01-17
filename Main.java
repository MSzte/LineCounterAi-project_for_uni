package pl.student;

import org.datavec.api.split.FileSplit;
import org.datavec.image.loader.NativeImageLoader;
import org.datavec.image.recordreader.ImageRecordReader;
import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.jfree.chart.ChartFactory;
import org.jfree.chart.ChartUtils;
import org.jfree.chart.JFreeChart;
import org.jfree.chart.plot.PlotOrientation;
import org.jfree.data.xy.XYSeries;
import org.jfree.data.xy.XYSeriesCollection;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.api.preprocessor.DataNormalization;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Collections;
import java.util.Random;

public class Main {

    // --- KONFIGURACJA ---
    private static final int HEIGHT = 100;
    private static final int WIDTH = 100;
    private static final int CHANNELS = 1;
    private static final int BATCH_SIZE = 32;
    private static final int EPOCHS = 40; // Dłuższy trening
    private static final int SEED = 123;
    private static final double LEARNING_RATE = 0.001;
    private static final String DATA_PATH = "images";

    public static void main(String[] args) throws Exception {
        System.out.println("=== START SYSTEMU AI (WERSJA POPRAWIONA) ===");

        // 1. GENEROWANIE DANYCH (Jeśli folder jest pusty lub usunięty)
        File dataDir = new File(DATA_PATH);
        if (!dataDir.exists() || dataDir.list().length == 0) {
            System.out.println(">> Generowanie NOWEGO zestawu danych (2000 obrazów)...");
            generateDataset(dataDir, 2000);
        } else {
            System.out.println(">> Wykryto dane w folderze " + DATA_PATH);
        }

        // 2. KONFIGURACJA SIECI (GŁĘBSZA ARCHITEKTURA)
        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
                .seed(SEED)
                .updater(new Adam(LEARNING_RATE))
                .weightInit(WeightInit.XAVIER)
                .list()
                // -- Blok 1
                .layer(0, new ConvolutionLayer.Builder(3, 3)
                        .nIn(CHANNELS)
                        .nOut(32)
                        .activation(Activation.RELU)
                        .build())
                .layer(1, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2)
                        .build())
                // -- Blok 2
                .layer(2, new ConvolutionLayer.Builder(3, 3)
                        .nOut(64)
                        .activation(Activation.RELU)
                        .build())
                .layer(3, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2)
                        .build())
                // -- Blok 3
                .layer(4, new ConvolutionLayer.Builder(3, 3)
                        .nOut(128)
                        .activation(Activation.RELU)
                        .build())
                .layer(5, new SubsamplingLayer.Builder(SubsamplingLayer.PoolingType.MAX)
                        .kernelSize(2, 2)
                        .build())
                // -- Flatten & Dense --
                .layer(6, new DenseLayer.Builder().nOut(256).activation(Activation.RELU).build()) // Więcej neuronów
                .layer(7, new OutputLayer.Builder(LossFunctions.LossFunction.MSE)
                        .nOut(1)
                        .activation(Activation.IDENTITY)
                        .build())
                .setInputType(InputType.convolutionalFlat(HEIGHT, WIDTH, CHANNELS))
                .build();

        MultiLayerNetwork model = new MultiLayerNetwork(conf);
        model.init();
        model.setListeners(new ScoreIterationListener(50));

        // 3. PRZYGOTOWANIE DANYCH
        System.out.println(">> Wczytywanie danych...");
        FileSplit fileSplit = new FileSplit(dataDir);

        // Generator etykiet
        org.datavec.api.io.labels.PathLabelGenerator labelMaker = new org.datavec.api.io.labels.PathLabelGenerator() {
            @Override
            public org.datavec.api.writable.Writable getLabelForPath(String path) {
                String parentDir = new File(path).getParentFile().getName();
                return new org.datavec.api.writable.DoubleWritable(Double.parseDouble(parentDir));
            }
            @Override
            public org.datavec.api.writable.Writable getLabelForPath(java.net.URI uri) {
                return getLabelForPath(new File(uri).toString());
            }
            @Override
            public boolean inferLabelClasses() { return false; }
        };

        ImageRecordReader recordReader = new ImageRecordReader(HEIGHT, WIDTH, CHANNELS, labelMaker);
        recordReader.initialize(fileSplit);
        recordReader.setLabels(Collections.singletonList("dummy"));

        DataSetIterator trainIter = new RecordReaderDataSetIterator(recordReader, BATCH_SIZE, 1, 1, true);

        DataNormalization scaler = new ImagePreProcessingScaler(0, 1);
        scaler.fit(trainIter);
        trainIter.setPreProcessor(scaler);

        // 4. TRENOWANIE
        System.out.println(">> Rozpoczynam trening (40 epok)... To chwilę potrwa.");
        XYSeries lossSeries = new XYSeries("MSE Loss");

        for (int i = 0; i < EPOCHS; i++) {
            model.fit(trainIter);
            double score = model.score();
            System.out.println("Epoka " + (i+1) + " / " + EPOCHS + " | Loss: " + score);
            lossSeries.add(i + 1, score);
            trainIter.reset();
        }

        // 5. ZAPIS
        System.out.println(">> Zapisywanie modelu...");
        model.save(new File("line_counter_model.zip"), true);
        generateChart(lossSeries, "Funkcja Straty (MSE)", "training_loss.png");
        System.out.println("GOTOWE!");
    }

    // --- METODA GENERUJĄCA DANE
    private static void generateDataset(File rootDir, int count) throws IOException {
        rootDir.mkdirs();
        Random rand = new Random();

        // Tworzymy foldery 0-15
        for(int k=0; k<=15; k++) new File(rootDir, String.valueOf(k)).mkdirs();

        for (int i = 0; i < count; i++) {
            BufferedImage img = new BufferedImage(WIDTH, HEIGHT, BufferedImage.TYPE_BYTE_GRAY);
            Graphics2D g2d = img.createGraphics();

            g2d.setColor(Color.BLACK);
            g2d.fillRect(0, 0, WIDTH, HEIGHT);

            int lines = rand.nextInt(16);
            g2d.setColor(Color.WHITE);
            g2d.setStroke(new BasicStroke(1));

            for (int j = 0; j < lines; j++) {
                int x1, y1, x2, y2;
                double length;
                do {
                    x1 = rand.nextInt(WIDTH);
                    y1 = rand.nextInt(HEIGHT);
                    x2 = rand.nextInt(WIDTH);
                    y2 = rand.nextInt(HEIGHT);
                    length = Math.sqrt(Math.pow(x2 - x1, 2) + Math.pow(y2 - y1, 2));
                } while (length < 15);
                // --------------------------------------------

                g2d.drawLine(x1, y1, x2, y2);
            }
            g2d.dispose();

            File outFile = new File(rootDir, lines + "/img_" + i + ".png");
            ImageIO.write(img, "png", outFile);
        }
    }

    private static void generateChart(XYSeries series, String title, String filename) throws IOException {
        XYSeriesCollection dataset = new XYSeriesCollection(series);
        JFreeChart chart = ChartFactory.createXYLineChart(title, "Epoka", "Wartość", dataset, PlotOrientation.VERTICAL, true, true, false);
        ChartUtils.saveChartAsPNG(new File(filename), chart, 800, 600);
    }
}