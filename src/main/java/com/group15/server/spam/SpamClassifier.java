package com.group15.server.spam;

import java.util.ArrayList;
import java.util.List;

import com.group15.server.operations.OperationManager;
import com.group15.server.utils.logger.Log;

/**
 * Manager that allows to schedule emails to be scanned and categorized as spam/not spam to multiple running instances of python spam detectors
 */
public class SpamClassifier {

    static private SpamClassifier instance;
    static private List<ClassifierContainer> containers = new ArrayList<>();

    private SpamClassifier(){
    }

    static private SpamClassifier Instance(){
        if(instance == null){
            instance = new SpamClassifier();
        }
        return instance;
    }

    private final int idStart = 1000;
    private final int idEnd = 1000;

    private void initContainers(){
        for(int i = idStart; i <= idEnd; i++){
            ClassifierContainer container = new ClassifierContainer(i);
            OperationManager.submitDaemon(container);
            containers.add(container);
        }
    }

    static public void start(){
        Instance().initContainers();
    }

    static public void ping(){
        Log.info("Pinging containers...");
        for(ClassifierContainer container : containers){ 
            container.ping();
        }
    }

}
