@EmbabelComponent
public class ForecastAction {
    @Action
    public Forecast forecast(String city) {
        return new Forecast(city, "clear");
    }
}
