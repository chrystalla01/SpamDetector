package com.group15.server.utils;

import java.io.IOException;
import java.io.InputStream;
import java.util.Properties;

import com.group15.server.Launch;
import com.group15.server.utils.logger.Log;

public class JWTSecretKey {

    private final Properties keyCfg;
    private String key;

    static private JWTSecretKey instance;

    private JWTSecretKey(){
        keyCfg = new Properties();
        try(InputStream fi = Launch.class.getClassLoader().getResourceAsStream("key.cfg")){
            this.keyCfg.load(fi);
            this.key = keyCfg.getProperty("JWT_SECRET_KEY");
            Log.debug("Loaded JWT_KEY : " + key.substring(0, 7) + "...\"");
        } catch(IOException e){
            Log.error("Error loading secret key for JWT token generation; Socket connections will not work as intented : " + e.getMessage());
        }
    }

    static private JWTSecretKey Instance(){
        if (instance == null) {
            instance = new JWTSecretKey();
        }
        return instance;
    }

    static public String get(){
        return Instance().key;
    }
}
