@EmbabelComponent
public class ForecastAction {
    public Forecast forecast(String city) {
        return new Forecast(city, "clear");
    }
}
