package pl.student;

import org.datavec.image.loader.NativeImageLoader;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;

import javax.swing.*;
import javax.swing.filechooser.FileNameExtensionFilter;
import java.awt.*;
import java.awt.event.ActionEvent;
import java.awt.event.ActionListener;
import java.io.File;

public class TestApp extends JFrame {

    private MultiLayerNetwork model;
    private JLabel imageLabel;
    private JLabel resultLabel;

    public TestApp() {
        super("System Zliczania Odcinków (AI)");

        // 1. Próba wczytania wytrenowanego modelu
        try {
            File modelFile = new File("line_counter_model.zip");
            if (!modelFile.exists()) {
                JOptionPane.showMessageDialog(this, "Błąd! Nie znaleziono pliku 'line_counter_model.zip'.\nNajpierw uruchom Main.java, aby wytrenować sieć!", "Brak Modelu", JOptionPane.ERROR_MESSAGE);
                System.exit(1);
            }
            System.out.println(">> Wczytywanie modelu...");
            model = MultiLayerNetwork.load(modelFile, true);
        } catch (Exception e) {
            e.printStackTrace();
            System.exit(1);
        }

        // 2. Budowa Interfejsu Graficznego (GUI)
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(500, 400);
        setLayout(new BorderLayout());

        // Panel górny z przyciskiem
        JPanel topPanel = new JPanel();
        JButton loadButton = new JButton("Wczytaj Obraz Testowy");
        loadButton.setFont(new Font("Arial", Font.BOLD, 14));
        topPanel.add(loadButton);
        add(topPanel, BorderLayout.NORTH);

        // Panel centralny na obrazek
        imageLabel = new JLabel("Brak obrazu", SwingConstants.CENTER);
        imageLabel.setPreferredSize(new Dimension(300, 300));
        add(new JScrollPane(imageLabel), BorderLayout.CENTER);

        // Panel dolny z wynikiem
        resultLabel = new JLabel("Wynik predykcji: -", SwingConstants.CENTER);
        resultLabel.setFont(new Font("Arial", Font.BOLD, 18));
        resultLabel.setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));
        add(resultLabel, BorderLayout.SOUTH);

        // 3. Logika przycisku
        loadButton.addActionListener(new ActionListener() {
            @Override
            public void actionPerformed(ActionEvent e) {
                JFileChooser fileChooser = new JFileChooser();
                // Ustawiamy folder startowy na folder projektu
                fileChooser.setCurrentDirectory(new File("."));
                fileChooser.setFileFilter(new FileNameExtensionFilter("Pliki graficzne (PNG, JPG)", "png", "jpg", "jpeg"));

                int result = fileChooser.showOpenDialog(TestApp.this);
                if (result == JFileChooser.APPROVE_OPTION) {
                    File selectedFile = fileChooser.getSelectedFile();
                    predictImage(selectedFile);
                }
            }
        });

        setLocationRelativeTo(null); // Wyśrodkuj na ekranie
        setVisible(true);
    }

    private void predictImage(File file) {
        try {
            // A. Wyświetl obrazek w oknie
            ImageIcon icon = new ImageIcon(new ImageIcon(file.getAbsolutePath()).getImage().getScaledInstance(200, 200, Image.SCALE_SMOOTH));
            imageLabel.setText("");
            imageLabel.setIcon(icon);

            // B. Przygotuj obraz dla sieci neuronowej
            NativeImageLoader loader = new NativeImageLoader(100, 100, 1); // 100x100, Grayscale
            INDArray image = loader.asMatrix(file);

            // WAŻNE: Normalizacja pikseli 0-255 -> 0-1
            ImagePreProcessingScaler scaler = new ImagePreProcessingScaler(0, 1);
            scaler.transform(image);

            // C. Zapytaj model o wynik
            INDArray output = model.output(image);
            double rawValue = output.getDouble(0); // Surowy wynik (np. 5.12)
            long roundedValue = Math.round(rawValue); // Zaokrąglenie (np. 5)

            // D. Pokaż wynik
            resultLabel.setText(String.format("Liczba odcinków: %d (Dokładnie: %.4f)", roundedValue, rawValue));

        } catch (Exception ex) {
            JOptionPane.showMessageDialog(this, "Błąd przetwarzania obrazu: " + ex.getMessage(), "Błąd", JOptionPane.ERROR_MESSAGE);
            ex.printStackTrace();
        }
    }

    public static void main(String[] args) {
        // Uruchomienie aplikacji w wątku Swing
        SwingUtilities.invokeLater(() -> new TestApp());
    }
}