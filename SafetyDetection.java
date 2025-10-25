package shavk.java;

import ai.djl.Application;
import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.modality.cv.Image;
import ai.djl.modality.cv.ImageFactory;
import ai.djl.modality.cv.output.DetectedObjects;
import ai.djl.modality.cv.output.DetectedObjects.DetectedObject;
import ai.djl.modality.cv.output.ImageBoundingBox;
import ai.djl.modality.cv.util.NDImageUtils;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.Translator;
import ai.djl.translate.TranslatorContext;
import ai.djl.translate.TranslateException;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;

import java.nio.file.Paths;
import java.util.List;

public class SafetyDetection {
    public static void main(String[] args) throws Exception {
        String modelPath = "model/yolov8_model.onnx";
        String imagePath = "images/test.jpg";

        Criteria<Image, DetectedObjects> criteria = Criteria.builder()
                .optApplication(Application.CV.OBJECT_DETECTION)
                .setTypes(Image.class, DetectedObjects.class)
                .optModelPath(Paths.get(modelPath))
                .optEngine("OnnxRuntime")
                .build();

        try (ZooModel<Image, DetectedObjects> model = criteria.loadModel();
             Predictor<Image, DetectedObjects> predictor = model.newPredictor()) {

            Image img = ImageFactory.getInstance().fromFile(Paths.get(imagePath));
            DetectedObjects detections = predictor.predict(img);

            System.out.println("Detections:");
            for (DetectedObject obj : detections.items()) {
                System.out.println(obj.getClassName() + " - " + obj.getProbability());
            }

            // Draw bounding boxes on the image
            Image newImage = img.duplicate();
            newImage.drawBoundingBoxes(detections);
            newImage.save(Paths.get("output.jpg"), "jpg");
            System.out.println("Result image saved as output.jpg");
        }
    }
}
